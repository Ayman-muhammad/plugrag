"""
Application service responsible for end-to-end RAG orchestration.

The service coordinates existing application services and domain
contracts. It deliberately contains no provider-specific logic and
does not duplicate retrieval, context assembly, or prompt rendering.

Operational failures are converted into structured RAGResult objects.
Programming errors, invalid collaborator contracts, and unexpected
exceptions are allowed to propagate so that defects are not hidden.

Telemetry is injected through the framework-independent Telemetry
protocol. NoOpTelemetry is used by default, preserving compatibility
with existing callers and keeping observability optional.

Telemetry is strictly best-effort:
    - Telemetry failures never change an application result.
    - Telemetry failures never suppress application exceptions.
    - Only predefined stage, outcome, and execution-status values are
      recorded.
    - No prompts, documents, retrieved evidence, generated responses,
      or exception messages are passed to telemetry.

The service is stateless between executions: all execution-specific
artifacts, timing measurements, and telemetry outcomes remain local
to execute().
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import TracebackType

from plugrag.application.context.context_assembly_policy import (
    ContextAssemblyPolicy,
)
from plugrag.application.context.context_assembly_result import (
    ContextAssemblyResult,
)
from plugrag.application.context.context_assembly_service import (
    ContextAssemblyService,
)
from plugrag.application.generation.generation_result import (
    GenerationResult,
    GenerationStatus,
)
from plugrag.application.generation.rag_execution_status import (
    RAGExecutionStatus,
)
from plugrag.application.generation.rag_failure_stage import (
    RAGFailureStage,
)
from plugrag.application.generation.rag_orchestration_request import (
    RAGOrchestrationRequest,
)
from plugrag.application.generation.rag_result import RAGResult
from plugrag.application.prompts.prompt_construction_service import (
    PromptConstructionService,
)
from plugrag.application.prompts.prompt_template import PromptTemplate
from plugrag.application.prompts.rendered_prompt import RenderedPrompt
from plugrag.application.retrieval.vector_store_service import (
    VectorStoreService,
)
from plugrag.domain.exceptions import PlugRAGOperationalError
from plugrag.domain.interfaces.generation_provider import (
    GenerationProvider,
)
from plugrag.domain.models.generation_request import GenerationRequest
from plugrag.domain.models.generation_response import (
    CompletionStatus,
    GenerationResponse,
)
from plugrag.domain.models.retrieved_evidence import RetrievedEvidence
from plugrag.domain.models.vector_search_result import VectorSearchResult
from plugrag.observability.noop_telemetry import NoOpTelemetry
from plugrag.observability.telemetry import (
    Telemetry,
    TelemetryOutcome,
    TelemetrySpan,
)

logger = logging.getLogger("plugrag.application.generation")

OperationTelemetryCallbacks = tuple[
    Callable[[RAGResult], None],
    Callable[[RAGFailureStage], None],
]


class RAGOrchestrationService:
    """
    Coordinate a complete retrieval-augmented generation execution.

    Dependencies are injected so that the orchestration layer remains
    independent of concrete infrastructure implementations.

    The service itself maintains no mutable execution state. A single
    instance can therefore be reused across requests, provided its
    injected collaborators support the same usage pattern.

    Telemetry is an optional dependency. When omitted, a stateless
    NoOpTelemetry implementation preserves the original behavior.
    """

    def __init__(
        self,
        retrieval_service: VectorStoreService,
        context_assembly_service: ContextAssemblyService,
        context_policy: ContextAssemblyPolicy,
        prompt_construction_service: PromptConstructionService,
        prompt_template: PromptTemplate,
        generation_provider: GenerationProvider,
        *,
        telemetry: Telemetry | None = None,
    ) -> None:
        """
        Initialize the orchestration service with validated dependencies.

        Concrete application collaborators are checked explicitly.
        GenerationProvider is validated structurally because Protocol
        implementations are not necessarily runtime-checkable.

        Args:
            retrieval_service: Application retrieval service.
            context_assembly_service: Context assembly service.
            context_policy: Evidence selection and context budget policy.
            prompt_construction_service: Prompt rendering service.
            prompt_template: Configured prompt template.
            generation_provider: Injected generation provider.
            telemetry: Optional framework-independent telemetry provider.

        Raises:
            TypeError: If a required dependency violates its contract.
        """

        if not isinstance(retrieval_service, VectorStoreService):
            raise TypeError(
                "retrieval_service must be a VectorStoreService."
            )

        if not isinstance(
            context_assembly_service,
            ContextAssemblyService,
        ):
            raise TypeError(
                "context_assembly_service must be a "
                "ContextAssemblyService."
            )

        if not isinstance(context_policy, ContextAssemblyPolicy):
            raise TypeError(
                "context_policy must be a ContextAssemblyPolicy."
            )

        if not isinstance(
            prompt_construction_service,
            PromptConstructionService,
        ):
            raise TypeError(
                "prompt_construction_service must be a "
                "PromptConstructionService."
            )

        if not isinstance(prompt_template, PromptTemplate):
            raise TypeError(
                "prompt_template must be a PromptTemplate."
            )

        if not callable(
            getattr(generation_provider, "generate", None)
        ):
            raise TypeError(
                "generation_provider must expose a callable generate()."
            )

        resolved_telemetry = (
            telemetry if telemetry is not None else NoOpTelemetry()
        )

        if not isinstance(resolved_telemetry, Telemetry):
            raise TypeError(
                "telemetry must implement the Telemetry protocol."
            )

        self._retrieval_service = retrieval_service
        self._context_assembly_service = context_assembly_service
        self._context_policy = context_policy
        self._prompt_construction_service = prompt_construction_service
        self._prompt_template = prompt_template
        self._generation_provider = generation_provider
        self._telemetry = resolved_telemetry

    def execute(
        self,
        request: RAGOrchestrationRequest,
    ) -> RAGResult:
        """
        Execute the complete RAG pipeline.

        Pipeline:
            1. Retrieve matching vector search results.
            2. Snapshot results into immutable evidence.
            3. Assemble evidence within the configured context budget.
            4. Return NO_EVIDENCE when no evidence is selected.
            5. Render the configured prompt template.
            6. Generate a response using the injected provider.
            7. Construct an immutable execution result.

        Recognized operational failures produce structured FAILED
        results containing all artifacts successfully produced before
        the failure.

        Unexpected exceptions and invalid collaborator outputs propagate.
        Telemetry failures are isolated from both successful and failed
        application executions.
        """

        if not isinstance(request, RAGOrchestrationRequest):
            raise TypeError(
                "request must be a RAGOrchestrationRequest."
            )

        execution_started = time.perf_counter()

        with self._instrument_operation(
            execution_started
        ) as operation_callbacks:
            record_result, record_failure_stage = operation_callbacks

            result = self._execute_pipeline(
                request=request,
                execution_started=execution_started,
                on_stage_failure=record_failure_stage,
            )

            record_result(result)
            return result

    def _execute_pipeline(
        self,
        request: RAGOrchestrationRequest,
        execution_started: float,
        on_stage_failure: Callable[[RAGFailureStage], None],
    ) -> RAGResult:
        """
        Execute the application pipeline without owning operation telemetry.

        Each predefined pipeline stage is instrumented independently.
        The outer operation scope records the final RAG result.

        The failure callback belongs to this execution only. It allows
        stage instrumentation to report failure attribution to the
        enclosing operation without storing request state on the service.
        """

        # Stage 1: Retrieval.
        with self._instrument_stage(
            RAGFailureStage.RETRIEVAL,
            on_failure=on_stage_failure,
        ) as mark_stage_failed:
            retrieval_results = self._retrieve(
                request=request,
                execution_started=execution_started,
            )

            if isinstance(retrieval_results, RAGResult):
                mark_stage_failed()

        if isinstance(retrieval_results, RAGResult):
            return retrieval_results

        # Stage 2: Immutable evidence snapshot creation.
        #
        # Snapshot conversion is intentionally outside operational
        # exception handling. Invalid retrieval output is a contract
        # violation, not an infrastructure failure.
        retrieved_evidence = tuple(
            RetrievedEvidence.from_search_result(result)
            for result in retrieval_results
        )

        # Stage 3: Context assembly.
        with self._instrument_stage(
            RAGFailureStage.CONTEXT_ASSEMBLY,
            on_failure=on_stage_failure,
        ) as mark_stage_failed:
            context_assembly = self._assemble_context(
                retrieved_evidence=retrieved_evidence,
                retrieval_results=retrieval_results,
                execution_started=execution_started,
            )

            if isinstance(context_assembly, RAGResult):
                mark_stage_failed()

        if isinstance(context_assembly, RAGResult):
            return context_assembly

        # Stage 4: Stop cleanly when context assembly selected no
        # evidence. An empty context must never be sent to generation.
        if context_assembly.selected_count == 0:
            self._record_skipped_stage(
                RAGFailureStage.GENERATION
            )

            return RAGResult(
                status=RAGExecutionStatus.NO_EVIDENCE,
                duration_ms=self._elapsed_ms(execution_started),
                retrieval_results=retrieval_results,
                retrieved_evidence=retrieved_evidence,
                context_assembly=context_assembly,
            )

        # Stage 5: Prompt construction.
        #
        # Prompt rendering errors are not converted into operational
        # failures. Invalid templates or variable contracts should
        # remain visible to the caller. The stage scope records failure
        # before allowing such exceptions to propagate.
        with self._instrument_stage(
            RAGFailureStage.PROMPT_CONSTRUCTION,
            on_failure=on_stage_failure,
        ):
            rendered_prompt = self._render_prompt(
                request=request,
                context_assembly=context_assembly,
            )

        # Stage 6: Generation.
        #
        # Provider invocation, response contract validation, and
        # GenerationResult construction all belong to this stage.
        # This ensures malformed provider responses are measured as
        # generation-stage failures rather than successful generation.
        with self._instrument_stage(
            RAGFailureStage.GENERATION,
            on_failure=on_stage_failure,
        ) as mark_stage_failed:
            generation_outcome = self._generate(
                request=request,
                rendered_prompt=rendered_prompt,
                retrieval_results=retrieval_results,
                retrieved_evidence=retrieved_evidence,
                context_assembly=context_assembly,
                execution_started=execution_started,
            )

            if isinstance(generation_outcome, RAGResult):
                mark_stage_failed()
                generation_result = None
            else:
                response, generation_duration_ms = generation_outcome

                # Validate the provider contract outside the operational
                # exception handler. A malformed response is a programming
                # or adapter contract defect, not a recognized provider
                # failure.
                if not isinstance(response, GenerationResponse):
                    raise TypeError(
                        "generation_provider.generate() must return a "
                        "GenerationResponse."
                    )

                generation_result = self._build_generation_result(
                    response=response,
                    duration_ms=generation_duration_ms,
                )

        if isinstance(generation_outcome, RAGResult):
            return generation_outcome

        if generation_result is None:
            # Defensive invariant: a successful generation outcome must
            # always produce a validated GenerationResult.
            raise RuntimeError(
                "Generation completed without a GenerationResult."
            )

        return RAGResult(
            status=self._map_execution_status(
                generation_result.status
            ),
            duration_ms=self._elapsed_ms(execution_started),
            retrieval_results=retrieval_results,
            retrieved_evidence=retrieved_evidence,
            context_assembly=context_assembly,
            rendered_prompt=rendered_prompt,
            generation=generation_result,
        )

    @contextmanager
    def _instrument_operation(
        self,
        execution_started: float,
    ) -> Iterator[OperationTelemetryCallbacks]:
        """
        Instrument one complete orchestration attempt.

        The yielded callbacks capture the final structured result and
        the stage responsible for an unexpected exception.

        Stage attribution is execution-local. An unexpected exception
        raised within an instrumented stage is attributed to that stage.
        An exception outside a stage retains a None failure stage.

        Telemetry span and metric failures are deliberately isolated.
        """

        context_manager = None
        span: TelemetrySpan | None = None
        entered = False

        try:
            context_manager = self._telemetry.start_rag_operation()
            span = context_manager.__enter__()
            entered = True
        except Exception:  # noqa: BLE001 - telemetry must be non-fatal
            self._log_telemetry_failure("operation_span_activation")

        status = RAGExecutionStatus.FAILED
        failure_stage: RAGFailureStage | None = None
        exception_info: tuple[
            type[BaseException] | None,
            BaseException | None,
            TracebackType | None,
        ] = (None, None, None)

        def record_result(result: RAGResult) -> None:
            """Capture bounded result metadata for final telemetry."""

            nonlocal status, failure_stage

            status = result.status
            failure_stage = result.failure_stage

        def record_failure_stage(stage: RAGFailureStage) -> None:
            """Capture the stage responsible for an execution failure."""

            nonlocal failure_stage

            failure_stage = stage

        try:
            yield record_result, record_failure_stage
        except BaseException:
            # Preserve unexpected application exceptions. Do not reset
            # failure_stage: the stage callback may already have supplied
            # accurate attribution for an exception raised inside a stage.
            exception_info = self._current_exception_info()
            status = RAGExecutionStatus.FAILED
            raise
        finally:
            outcome = self._operation_outcome(status)

            self._finish_span(
                context_manager=context_manager,
                span=span,
                entered=entered,
                outcome=outcome,
                exception_info=exception_info,
            )

            try:
                self._telemetry.record_rag_result(
                    status=status,
                    duration_ms=self._elapsed_ms(execution_started),
                    failure_stage=failure_stage,
                )
            except Exception:  # noqa: BLE001 - telemetry must be non-fatal
                self._log_telemetry_failure(
                    "operation_metric_recording"
                )

    @contextmanager
    def _instrument_stage(
        self,
        stage: RAGFailureStage,
        *,
        on_failure: Callable[[RAGFailureStage], None] | None = None,
    ) -> Iterator[Callable[[], None]]:
        """
        Instrument one predefined pipeline stage.

        The yielded callback marks a structured operational failure.
        Unexpected exceptions also mark the stage as failed and propagate.

        When supplied, on_failure reports the stage to the enclosing
        operation scope. The callback is local to the current execution
        and does not introduce shared mutable service state.
        """

        stage_started = time.perf_counter()

        context_manager = None
        span: TelemetrySpan | None = None
        entered = False

        try:
            context_manager = self._telemetry.start_rag_stage(stage)
            span = context_manager.__enter__()
            entered = True
        except Exception:  # noqa: BLE001 - telemetry must be non-fatal
            self._log_telemetry_failure("stage_span_activation")

        outcome = TelemetryOutcome.COMPLETED
        exception_info: tuple[
            type[BaseException] | None,
            BaseException | None,
            TracebackType | None,
        ] = (None, None, None)

        def mark_stage_failed() -> None:
            """Mark and attribute a structured failure for this stage."""

            nonlocal outcome

            outcome = TelemetryOutcome.FAILED

            if on_failure is not None:
                on_failure(stage)

        try:
            yield mark_stage_failed
        except BaseException:
            outcome = TelemetryOutcome.FAILED
            exception_info = self._current_exception_info()

            if on_failure is not None:
                on_failure(stage)

            raise
        finally:
            self._finish_span(
                context_manager=context_manager,
                span=span,
                entered=entered,
                outcome=outcome,
                exception_info=exception_info,
            )

            try:
                self._telemetry.record_rag_stage(
                    stage=stage,
                    outcome=outcome,
                    duration_ms=self._elapsed_ms(stage_started),
                )
            except Exception:  # noqa: BLE001 - telemetry must be non-fatal
                self._log_telemetry_failure("stage_metric_recording")

    def _record_skipped_stage(
        self,
        stage: RAGFailureStage,
    ) -> None:
        """
        Record a deliberately skipped pipeline stage.

        No tracing span is created because the stage did not execute.
        A zero-duration metric records the explicit SKIPPED outcome.
        """

        try:
            self._telemetry.record_rag_stage(
                stage=stage,
                outcome=TelemetryOutcome.SKIPPED,
                duration_ms=0.0,
            )
        except Exception:  # noqa: BLE001 - telemetry must be non-fatal
            self._log_telemetry_failure("skipped_stage_metric_recording")

    @staticmethod
    def _finish_span(
        *,
        context_manager: object | None,
        span: TelemetrySpan | None,
        entered: bool,
        outcome: TelemetryOutcome,
        exception_info: tuple[
            type[BaseException] | None,
            BaseException | None,
            TracebackType | None,
        ],
    ) -> None:
        """
        Finalize an activated telemetry span without masking application work.

        Span outcome recording and context-manager exit are independent
        best-effort operations. Neither is permitted to replace an
        application result or exception.
        """

        if span is not None:
            try:
                span.set_outcome(outcome)
            except Exception:  # noqa: BLE001 - telemetry must be non-fatal
                RAGOrchestrationService._log_telemetry_failure(
                    "span_outcome_recording"
                )

        if entered and context_manager is not None:
            try:
                context_manager.__exit__(*exception_info)
            except Exception:  # noqa: BLE001 - preserve application outcome
                RAGOrchestrationService._log_telemetry_failure(
                    "span_finalization"
                )

    @staticmethod
    def _current_exception_info() -> tuple[
        type[BaseException] | None,
        BaseException | None,
        TracebackType | None,
    ]:
        """Return the active exception triple without inspecting its content."""

        import sys

        return sys.exc_info()

    @staticmethod
    def _operation_outcome(
        status: RAGExecutionStatus,
    ) -> TelemetryOutcome:
        """Map a final RAG status to its bounded telemetry outcome."""

        if status is RAGExecutionStatus.FAILED:
            return TelemetryOutcome.FAILED

        if status is RAGExecutionStatus.NO_EVIDENCE:
            return TelemetryOutcome.SKIPPED

        return TelemetryOutcome.COMPLETED

    @staticmethod
    def _log_telemetry_failure(operation: str) -> None:
        """
        Log telemetry integration failures without exception details.

        The operation label is a fixed internal value. Exception messages,
        application data, endpoint values, and credentials are excluded.

        Logging is itself an optional observability dependency. A broken
        logging handler must therefore never escape this failure boundary
        and change the outcome of the RAG application operation.
        """

        try:
            logger.warning(
                "RAG telemetry operation failed: %s",
                operation,
            )
        except Exception:  # noqa: BLE001, S110 - logging must be non-fatal
            pass

    def _retrieve(
        self,
        request: RAGOrchestrationRequest,
        execution_started: float,
    ) -> tuple[VectorSearchResult, ...] | RAGResult:
        """
        Execute vector retrieval.

        A recognized operational failure is returned as a structured
        retrieval-stage failure. Other exceptions propagate.
        """

        try:
            results = self._retrieval_service.search(
                query=request.query,
                limit=request.retrieval_limit,
                filters=request.search_filter,
                min_score=request.min_score,
            )
        except PlugRAGOperationalError as exc:
            return self._build_failure_result(
                stage=RAGFailureStage.RETRIEVAL,
                execution_started=execution_started,
                error=exc,
            )

        # Normalize the search collection to an immutable tuple.
        # Invalid collection behavior is deliberately not hidden.
        return tuple(results)

    def _assemble_context(
        self,
        retrieved_evidence: tuple[RetrievedEvidence, ...],
        retrieval_results: tuple[VectorSearchResult, ...],
        execution_started: float,
    ) -> ContextAssemblyResult | RAGResult:
        """
        Assemble retrieved evidence using the configured token policy.

        Retrieval artifacts are preserved when context assembly fails.
        """

        try:
            return self._context_assembly_service.assemble(
                evidence=retrieved_evidence,
                policy=self._context_policy,
            )
        except PlugRAGOperationalError as exc:
            return self._build_failure_result(
                stage=RAGFailureStage.CONTEXT_ASSEMBLY,
                execution_started=execution_started,
                error=exc,
                retrieval_results=retrieval_results,
                retrieved_evidence=retrieved_evidence,
            )

    def _render_prompt(
        self,
        request: RAGOrchestrationRequest,
        context_assembly: ContextAssemblyResult,
    ) -> RenderedPrompt:
        """
        Render the configured prompt using query and assembled context.

        Request-level variables cannot override the reserved query and
        context values because the request model validates those names.
        """

        variables = {
            "query": request.query,
            "context": context_assembly.context,
            **request.prompt_variables,
        }

        return self._prompt_construction_service.render(
            template=self._prompt_template,
            variables=variables,
        )

    def _generate(
        self,
        request: RAGOrchestrationRequest,
        rendered_prompt: RenderedPrompt,
        retrieval_results: tuple[VectorSearchResult, ...],
        retrieved_evidence: tuple[RetrievedEvidence, ...],
        context_assembly: ContextAssemblyResult,
        execution_started: float,
    ) -> tuple[GenerationResponse, float] | RAGResult:
        """
        Invoke the generation provider and measure generation duration.

        On recognized operational failure, the failed generation result
        and every successfully produced upstream artifact are retained.

        The duration is returned as a local value rather than stored on
        the service instance, avoiding cross-request state interference.
        """

        generation_request = GenerationRequest(
            prompt=rendered_prompt.prompt,
            system_instruction=rendered_prompt.system_instruction,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            timeout_seconds=request.timeout_seconds,
        )

        generation_started = time.perf_counter()

        try:
            response = self._generation_provider.generate(
                generation_request
            )
        except PlugRAGOperationalError as exc:
            generation_duration_ms = self._elapsed_ms(
                generation_started
            )

            failed_generation = GenerationResult(
                status=GenerationStatus.FAILED,
                duration_ms=generation_duration_ms,
                error_type=type(exc).__name__,
                error_message=self._error_message(exc),
            )

            return self._build_failure_result(
                stage=RAGFailureStage.GENERATION,
                execution_started=execution_started,
                error=exc,
                retrieval_results=retrieval_results,
                retrieved_evidence=retrieved_evidence,
                context_assembly=context_assembly,
                rendered_prompt=rendered_prompt,
                generation=failed_generation,
            )

        generation_duration_ms = self._elapsed_ms(
            generation_started
        )

        return response, generation_duration_ms

    @staticmethod
    def _build_generation_result(
        response: GenerationResponse,
        duration_ms: float,
    ) -> GenerationResult:
        """
        Translate a normalized provider response into an application result.
        """

        if response.completion_status is CompletionStatus.COMPLETED:
            status = GenerationStatus.COMPLETED
        elif response.completion_status is CompletionStatus.INCOMPLETE:
            status = GenerationStatus.INCOMPLETE
        else:
            raise ValueError(
                "Unsupported generation completion status: "
                f"{response.completion_status!r}."
            )

        return GenerationResult(
            status=status,
            duration_ms=duration_ms,
            response=response,
        )

    @staticmethod
    def _map_execution_status(
        generation_status: GenerationStatus,
    ) -> RAGExecutionStatus:
        """
        Map generation completion to the corresponding RAG status.

        Generation failures are handled separately because they require
        failure-stage diagnostics and preserved upstream artifacts.
        """

        if generation_status is GenerationStatus.COMPLETED:
            return RAGExecutionStatus.COMPLETED

        if generation_status is GenerationStatus.INCOMPLETE:
            return RAGExecutionStatus.INCOMPLETE

        raise ValueError(
            "A failed generation result cannot be mapped to a "
            "successful RAG execution status."
        )

    def _build_failure_result(
        self,
        stage: RAGFailureStage,
        execution_started: float,
        error: PlugRAGOperationalError,
        retrieval_results: tuple[VectorSearchResult, ...] | None = None,
        retrieved_evidence: tuple[RetrievedEvidence, ...] | None = None,
        context_assembly: ContextAssemblyResult | None = None,
        rendered_prompt: RenderedPrompt | None = None,
        generation: GenerationResult | None = None,
    ) -> RAGResult:
        """
        Build a structured failure result while retaining prior artifacts.

        The optional artifacts represent completed pipeline stages.
        Their validity and stage compatibility are enforced by RAGResult.
        """

        return RAGResult(
            status=RAGExecutionStatus.FAILED,
            duration_ms=self._elapsed_ms(execution_started),
            retrieval_results=retrieval_results,
            retrieved_evidence=retrieved_evidence,
            context_assembly=context_assembly,
            rendered_prompt=rendered_prompt,
            generation=generation,
            failure_stage=stage,
            error_type=type(error).__name__,
            error_message=self._error_message(error),
        )

    @staticmethod
    def _error_message(error: Exception) -> str:
        """
        Produce a non-empty diagnostic message for a failed execution.
        """

        return str(error).strip() or type(error).__name__

    @staticmethod
    def _elapsed_ms(started_at: float) -> float:
        """
        Return non-negative elapsed time in milliseconds.

        perf_counter() is monotonic and is therefore suitable for
        measuring execution durations.
        """

        return max(
            0.0,
            (time.perf_counter() - started_at) * 1000.0,
        )
