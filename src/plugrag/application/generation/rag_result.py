"""
Immutable application-level result of a complete RAG orchestration attempt.

RAGResult preserves the artifacts produced by each successful pipeline
stage. If a later stage fails, earlier successful artifacts remain
available for diagnostics, observability and controlled recovery.

The model deliberately distinguishes:

- None:
    A stage did not successfully produce its artifact.

- An empty tuple:
    A stage succeeded and produced no items.

For example, an empty retrieval tuple means retrieval succeeded but found
nothing. None means retrieval did not produce a successful result.

Operational failures are represented as FAILED results. Invalid inputs
and programming errors should still raise exceptions before a result is
constructed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

from plugrag.application.context.context_assembly_result import (
    ContextAssemblyResult,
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
from plugrag.application.prompts.rendered_prompt import RenderedPrompt
from plugrag.domain.models.retrieved_evidence import RetrievedEvidence
from plugrag.domain.models.vector_search_result import VectorSearchResult


@dataclass(frozen=True, slots=True)
class RAGResult:
    """
    Immutable outcome and execution history of one RAG pipeline attempt.

    Attributes:
        status:
            Overall orchestration outcome.

        duration_ms:
            Total elapsed orchestration time in milliseconds. This is
            independent of the individual generation duration.

        retrieval_results:
            Original ordered vector-search results. None means retrieval
            did not complete successfully. An empty tuple means it
            completed successfully but found no results.

        retrieved_evidence:
            Immutable snapshots created from the original retrieval
            results. None means snapshot creation did not complete.

        context_assembly:
            Result of evidence selection and context construction.
            None means context assembly did not complete.

        rendered_prompt:
            Provider-independent rendered prompt and template provenance.
            None means prompt construction did not complete.

        generation:
            Outcome of the generation operation. None means generation
            was not attempted.

        failure_stage:
            Pipeline stage responsible for an operational failure.
            Required only when status is FAILED.

        error_type:
            Stable exception class/type name for an operational failure.

        error_message:
            Human-readable operational failure description.

    Failure preservation policy:

        RETRIEVAL:
            May retain raw retrieval results if vector search succeeded
            but evidence snapshot creation failed. No later artifacts
            are permitted.

        CONTEXT_ASSEMBLY:
            Retains successful retrieval results and evidence snapshots.

        PROMPT_CONSTRUCTION:
            Retains retrieval, evidence and context assembly artifacts.

        GENERATION:
            Retains all previous artifacts and the failed GenerationResult.

    Successful outcomes:

        COMPLETED:
            Requires every pipeline artifact and a completed generation.

        INCOMPLETE:
            Requires every pipeline artifact and an incomplete generation.

        NO_EVIDENCE:
            Requires successful retrieval and context assembly, but no
            selected evidence. Prompt construction and generation must
            not have been attempted.
    """

    status: RAGExecutionStatus
    duration_ms: float

    retrieval_results: tuple[VectorSearchResult, ...] | None = None
    retrieved_evidence: tuple[RetrievedEvidence, ...] | None = None
    context_assembly: ContextAssemblyResult | None = None
    rendered_prompt: RenderedPrompt | None = None
    generation: GenerationResult | None = None

    failure_stage: RAGFailureStage | None = None
    error_type: str | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        """Validate execution state and cross-stage artifact consistency."""

        self._validate_status()
        self._validate_duration()
        self._validate_artifact_types()
        self._validate_failure_diagnostics()
        self._validate_pipeline_artifact_consistency()

        if self.status is RAGExecutionStatus.FAILED:
            self._validate_failed_execution()
        elif self.status is RAGExecutionStatus.NO_EVIDENCE:
            self._validate_no_evidence_execution()
        elif self.status is RAGExecutionStatus.COMPLETED:
            self._validate_generated_execution(
                expected_generation_status=GenerationStatus.COMPLETED,
            )
        elif self.status is RAGExecutionStatus.INCOMPLETE:
            self._validate_generated_execution(
                expected_generation_status=GenerationStatus.INCOMPLETE,
            )

    def _validate_status(self) -> None:
        """Require a supported overall execution status."""

        if not isinstance(self.status, RAGExecutionStatus):
            raise TypeError(
                "status must be a RAGExecutionStatus value."
            )

    def _validate_duration(self) -> None:
        """Require a finite, non-negative total duration."""

        if isinstance(self.duration_ms, bool) or not isinstance(
            self.duration_ms,
            Real,
        ):
            raise TypeError("duration_ms must be a real number.")

        if not math.isfinite(self.duration_ms):
            raise ValueError("duration_ms must be finite.")

        if self.duration_ms < 0:
            raise ValueError("duration_ms cannot be negative.")

        object.__setattr__(self, "duration_ms", float(self.duration_ms))

    def _validate_artifact_types(self) -> None:
        """Validate all optional pipeline artifact containers and values."""

        if self.retrieval_results is not None:
            if not isinstance(self.retrieval_results, tuple):
                raise TypeError("retrieval_results must be a tuple or None.")

            if any(
                not isinstance(item, VectorSearchResult)
                for item in self.retrieval_results
            ):
                raise TypeError(
                    "retrieval_results must contain only "
                    "VectorSearchResult instances."
                )

        if self.retrieved_evidence is not None:
            if not isinstance(self.retrieved_evidence, tuple):
                raise TypeError(
                    "retrieved_evidence must be a tuple or None."
                )

            if any(
                not isinstance(item, RetrievedEvidence)
                for item in self.retrieved_evidence
            ):
                raise TypeError(
                    "retrieved_evidence must contain only "
                    "RetrievedEvidence instances."
                )

        if self.context_assembly is not None and not isinstance(
            self.context_assembly,
            ContextAssemblyResult,
        ):
            raise TypeError(
                "context_assembly must be a ContextAssemblyResult or None."
            )

        if self.rendered_prompt is not None and not isinstance(
            self.rendered_prompt,
            RenderedPrompt,
        ):
            raise TypeError(
                "rendered_prompt must be a RenderedPrompt or None."
            )

        if self.generation is not None and not isinstance(
            self.generation,
            GenerationResult,
        ):
            raise TypeError(
                "generation must be a GenerationResult or None."
            )

        if self.failure_stage is not None and not isinstance(
            self.failure_stage,
            RAGFailureStage,
        ):
            raise TypeError(
                "failure_stage must be a RAGFailureStage value or None."
            )

    def _validate_failure_diagnostics(self) -> None:
        """Validate error fields independently of the execution state."""

        for field_name in ("error_type", "error_message"):
            value = getattr(self, field_name)

            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(
                    f"{field_name} must be None or a non-empty string."
                )

    def _validate_pipeline_artifact_consistency(self) -> None:
        """
        Ensure successful pipeline artifacts agree with one another.

        Raw retrieval results can exist without evidence snapshots only
        for a retrieval-stage failure. This supports preservation when
        vector search succeeded but snapshot conversion failed.
        """

        if self.retrieved_evidence is not None:
            if self.retrieval_results is None:
                raise ValueError(
                    "Evidence snapshots require successful retrieval results."
                )

            if len(self.retrieved_evidence) != len(self.retrieval_results):
                raise ValueError(
                    "Retrieval results and evidence snapshots must have "
                    "the same number of items."
                )

            for position, (search_result, evidence) in enumerate(
                zip(
                    self.retrieval_results,
                    self.retrieved_evidence,
                    strict=True,
                )
            ):
                if search_result.chunk_id != evidence.chunk_id:
                    raise ValueError(
                        "Retrieval result and evidence chunk IDs must match "
                        f"at position {position}."
                    )

        if self.context_assembly is not None:
            if self.retrieval_results is None:
                raise ValueError(
                    "Context assembly requires successful retrieval results."
                )

            if self.retrieved_evidence is None:
                raise ValueError(
                    "Context assembly requires successful evidence snapshots."
                )

            if (
                self.context_assembly.retrieved_count
                != len(self.retrieved_evidence)
            ):
                raise ValueError(
                    "Context assembly retrieved_count must match the "
                    "number of evidence snapshots."
                )

            self._validate_context_positions()

    def _validate_context_positions(self) -> None:
        """Verify selected and excluded records refer to original evidence."""

        assert self.context_assembly is not None
        assert self.retrieved_evidence is not None

        for selected in self.context_assembly.selected_evidence:
            expected = self.retrieved_evidence[
                selected.retrieval_position
            ]

            if selected.evidence.chunk_id != expected.chunk_id:
                raise ValueError(
                    "Selected evidence must match the original evidence "
                    "at its retrieval position."
                )

        for excluded in self.context_assembly.excluded_evidence:
            expected = self.retrieved_evidence[
                excluded.retrieval_position
            ]

            if excluded.chunk_id != expected.chunk_id:
                raise ValueError(
                    "Excluded evidence must match the original evidence "
                    "at its retrieval position."
                )

    def _validate_failed_execution(self) -> None:
        """Enforce failure-stage-specific artifact preservation."""

        if self.failure_stage is None:
            raise ValueError(
                "A failed RAG result requires failure_stage."
            )

        if self.error_type is None or self.error_message is None:
            raise ValueError(
                "A failed RAG result requires error_type and error_message."
            )

        if self.failure_stage is RAGFailureStage.RETRIEVAL:
            if self.retrieved_evidence is not None:
                raise ValueError(
                    "A retrieval failure cannot contain completed "
                    "evidence snapshots."
                )

            self._require_absent(
                context_assembly=self.context_assembly,
                rendered_prompt=self.rendered_prompt,
                generation=self.generation,
            )

            # Raw retrieval results are deliberately permitted here:
            # vector search may have succeeded before snapshot conversion
            # failed.

        elif self.failure_stage is RAGFailureStage.CONTEXT_ASSEMBLY:
            self._require_retrieval_and_evidence()
            self._require_absent(
                context_assembly=self.context_assembly,
                rendered_prompt=self.rendered_prompt,
                generation=self.generation,
            )

        elif self.failure_stage is RAGFailureStage.PROMPT_CONSTRUCTION:
            self._require_context()
            self._require_non_empty_selected_context()
            self._require_absent(
                rendered_prompt=self.rendered_prompt,
                generation=self.generation,
            )

        elif self.failure_stage is RAGFailureStage.GENERATION:
            self._require_context()
            self._require_non_empty_selected_context()

            if self.rendered_prompt is None:
                raise ValueError(
                    "A generation failure must retain the rendered prompt."
                )

            if self.generation is None:
                raise ValueError(
                    "A generation failure requires a GenerationResult."
                )

            if self.generation.status is not GenerationStatus.FAILED:
                raise ValueError(
                    "A generation-stage failure requires a failed "
                    "GenerationResult."
                )

            if self.generation.error_type != self.error_type:
                raise ValueError(
                    "RAG and generation failure error_type values must match."
                )

            if self.generation.error_message != self.error_message:
                raise ValueError(
                    "RAG and generation failure error_message values "
                    "must match."
                )

    def _validate_no_evidence_execution(self) -> None:
        """Require successful retrieval and context assembly with no selection."""

        self._validate_no_failure_diagnostics()

        self._require_context()

        assert self.context_assembly is not None

        if self.context_assembly.selected_count != 0:
            raise ValueError(
                "NO_EVIDENCE requires context assembly to select no evidence."
            )

        self._require_absent(
            rendered_prompt=self.rendered_prompt,
            generation=self.generation,
        )

    def _validate_generated_execution(
        self,
        *,
        expected_generation_status: GenerationStatus,
    ) -> None:
        """Validate completed and incomplete end-to-end executions."""

        self._validate_no_failure_diagnostics()
        self._require_context()
        self._require_non_empty_selected_context()

        if self.rendered_prompt is None:
            raise ValueError(
                "A generated RAG result requires a rendered prompt."
            )

        if self.generation is None:
            raise ValueError(
                "A generated RAG result requires a generation result."
            )

        if self.generation.status is not expected_generation_status:
            raise ValueError(
                "Overall RAG status must match the generation result status."
            )

    def _validate_no_failure_diagnostics(self) -> None:
        """Reject failure metadata on non-failed outcomes."""

        if (
            self.failure_stage is not None
            or self.error_type is not None
            or self.error_message is not None
        ):
            raise ValueError(
                "Non-failed RAG results cannot contain failure diagnostics."
            )

    def _require_retrieval_and_evidence(self) -> None:
        """Require successful retrieval and evidence snapshot artifacts."""

        if self.retrieval_results is None:
            raise ValueError(
                "This failure stage requires successful retrieval results."
            )

        if self.retrieved_evidence is None:
            raise ValueError(
                "This failure stage requires successful evidence snapshots."
            )

    def _require_context(self) -> None:
        """Require successful retrieval, snapshots and context assembly."""

        self._require_retrieval_and_evidence()

        if self.context_assembly is None:
            raise ValueError(
                "This execution outcome requires successful context assembly."
            )

    def _require_non_empty_selected_context(self) -> None:
        """Prevent prompt construction or generation without selected evidence."""

        assert self.context_assembly is not None

        if self.context_assembly.selected_count == 0:
            raise ValueError(
                "Prompt construction and generation require selected evidence."
            )

    @staticmethod
    def _require_absent(**artifacts: object) -> None:
        """Reject artifacts belonging to stages that were not reached."""

        present = [
            name for name, value in artifacts.items() if value is not None
        ]

        if present:
            names = ", ".join(present)
            raise ValueError(
                f"Artifacts must be absent because their stages were not "
                f"successfully reached: {names}."
            )

    @property
    def is_successful(self) -> bool:
        """Return whether the RAG operation completed normally."""

        return self.status is RAGExecutionStatus.COMPLETED

    @property
    def has_partial_output(self) -> bool:
        """Return whether an incomplete generated response is available."""

        return self.status is RAGExecutionStatus.INCOMPLETE

    @property
    def has_evidence(self) -> bool:
        """Return whether context assembly selected at least one evidence item."""

        return (
            self.context_assembly is not None
            and self.context_assembly.selected_count > 0
        )

    @property
    def has_generation_output(self) -> bool:
        """Return whether a generated response is available."""

        return (
            self.generation is not None
            and self.generation.response is not None
        )
