
"""
Application service responsible for end-to-end RAG orchestration.

The service coordinates existing application services and domain
contracts. It deliberately contains no provider-specific logic and
does not duplicate retrieval, context assembly, or prompt rendering.

Operational failures are converted into structured RAGResult objects.
Programming errors, invalid collaborator contracts, and unexpected
exceptions are allowed to propagate so that defects are not hidden.

The service is stateless between executions: all execution-specific
artifacts and timing measurements remain local to execute().
"""

from __future__ import annotations

import time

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


class RAGOrchestrationService:
    """
    Coordinate a complete retrieval-augmented generation execution.

    Dependencies are injected so that the orchestration layer remains
    independent of concrete infrastructure implementations.

    The service itself maintains no mutable execution state. A single
    instance can therefore be reused across requests, provided its
    injected collaborators support the same usage pattern.
    """

    def __init__(
        self,
        retrieval_service: VectorStoreService,
        context_assembly_service: ContextAssemblyService,
        context_policy: ContextAssemblyPolicy,
        prompt_construction_service: PromptConstructionService,
        prompt_template: PromptTemplate,
        generation_provider: GenerationProvider,
    ) -> None:
        """
        Initialize the orchestration service with validated dependencies.

        Concrete application collaborators are checked explicitly.
        GenerationProvider is validated structurally because Protocol
        implementations are not necessarily runtime-checkable.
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

        self._retrieval_service = retrieval_service
        self._context_assembly_service = context_assembly_service
        self._context_policy = context_policy
        self._prompt_construction_service = prompt_construction_service
        self._prompt_template = prompt_template
        self._generation_provider = generation_provider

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
        """

        if not isinstance(request, RAGOrchestrationRequest):
            raise TypeError(
                "request must be a RAGOrchestrationRequest."
            )

        execution_started = time.perf_counter()

        # Stage 1: Retrieval.
        retrieval_results = self._retrieve(
            request=request,
            execution_started=execution_started,
        )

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
        context_assembly = self._assemble_context(
            retrieved_evidence=retrieved_evidence,
            retrieval_results=retrieval_results,
            execution_started=execution_started,
        )

        if isinstance(context_assembly, RAGResult):
            return context_assembly

        # Stage 4: Stop cleanly when context assembly selected no
        # evidence. An empty context must never be sent to generation.
        if context_assembly.selected_count == 0:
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
        # remain visible to the caller.
        rendered_prompt = self._render_prompt(
            request=request,
            context_assembly=context_assembly,
        )

        # Stage 6: Generation.
        generation_outcome = self._generate(
            request=request,
            rendered_prompt=rendered_prompt,
            retrieval_results=retrieval_results,
            retrieved_evidence=retrieved_evidence,
            context_assembly=context_assembly,
            execution_started=execution_started,
        )

        if isinstance(generation_outcome, RAGResult):
            return generation_outcome

        response, generation_duration_ms = generation_outcome

        # Validate the provider contract outside the operational
        # exception handler. A malformed response is a programming or
        # adapter contract defect, not a recognized provider failure.
        if not isinstance(response, GenerationResponse):
            raise TypeError(
                "generation_provider.generate() must return a "
                "GenerationResponse."
            )

        generation_result = self._build_generation_result(
            response=response,
            duration_ms=generation_duration_ms,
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
