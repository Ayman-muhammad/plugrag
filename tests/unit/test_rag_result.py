"""Unit tests for immutable RAG orchestration result contracts."""

import pytest

from plugrag.application.context.context_assembly_policy import (
    ContextAssemblyPolicy,
)
from plugrag.application.context.context_assembly_service import (
    ContextAssemblyService,
)
from plugrag.application.context.token_counter import TokenCount
from plugrag.application.generation import (
    GenerationResult,
    GenerationStatus,
    RAGExecutionStatus,
    RAGFailureStage,
    RAGResult,
)
from plugrag.application.prompts.rendered_prompt import RenderedPrompt
from plugrag.domain.models.chunk import Chunk
from plugrag.domain.models.embedded_chunk import EmbeddedChunk
from plugrag.domain.models.generation_response import (
    CompletionStatus,
    GenerationResponse,
)
from plugrag.domain.models.retrieved_evidence import RetrievedEvidence
from plugrag.domain.models.vector_search_result import VectorSearchResult


class CharacterTokenCounter:
    """Deterministic test-only token estimator."""

    def count_tokens(self, text: str) -> TokenCount:
        return TokenCount(
            count=len(text),
            counter_id="character-estimator-v1",
            is_exact=False,
        )


def make_search_result(
    chunk_id: str = "chunk-001",
    content: str = "Evidence content.",
    *,
    score: float = 0.95,
    document_id: str = "document-001",
    source: str = "handbook.pdf",
    chunk_index: int = 0,
) -> VectorSearchResult:
    """Build a valid search result using the real domain models."""

    chunk = Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        source=source,
        content=content,
        chunk_index=chunk_index,
        start_char=0,
        end_char=len(content),
        metadata={"section": "introduction"},
    )

    embedded_chunk = EmbeddedChunk(
        chunk=chunk,
        vector=(0.1, 0.2, 0.3),
        model_name="test-embedding-model",
    )

    return VectorSearchResult(
        embedded_chunk=embedded_chunk,
        score=score,
    )


def make_retrieval(
    count: int = 2,
) -> tuple[VectorSearchResult, ...]:
    """Create a deterministic ordered retrieval result."""

    return tuple(
        make_search_result(
            chunk_id=f"chunk-{index:03d}",
            content=f"Evidence passage {index}.",
            chunk_index=index,
        )
        for index in range(1, count + 1)
    )


def make_evidence(
    results: tuple[VectorSearchResult, ...],
) -> tuple[RetrievedEvidence, ...]:
    """Snapshot the original retrieval results."""

    return tuple(
        RetrievedEvidence.from_search_result(result)
        for result in results
    )


def make_context(
    evidence: tuple[RetrievedEvidence, ...],
    *,
    max_tokens: int = 10_000,
) -> object:
    """Assemble evidence using the real context assembly service."""

    service = ContextAssemblyService(CharacterTokenCounter())

    return service.assemble(
        evidence,
        ContextAssemblyPolicy(
            max_tokens=max_tokens,
            include_provenance=False,
        ),
    )


def make_prompt() -> RenderedPrompt:
    """Create a valid rendered prompt with template provenance."""

    return RenderedPrompt(
        template_id="grounded-answer",
        template_version="1.0.0",
        prompt="Answer the question using the supplied evidence.",
        system_instruction="Use only the supplied evidence.",
    )


def make_generation(
    status: GenerationStatus = GenerationStatus.COMPLETED,
) -> GenerationResult:
    """Create a valid completed or incomplete generation result."""

    completion_status = (
        CompletionStatus.COMPLETED
        if status is GenerationStatus.COMPLETED
        else CompletionStatus.INCOMPLETE
    )

    response = GenerationResponse(
        text="The evidence supports this answer.",
        model_name="test-generation-model",
        completion_status=completion_status,
        finish_reason="stop",
    )

    return GenerationResult(
        status=status,
        duration_ms=125.5,
        response=response,
    )


def make_failed_generation(
    error_type: str = "ProviderUnavailableError",
    error_message: str = "The generation provider is unavailable.",
) -> GenerationResult:
    """Create a valid failed generation result."""

    return GenerationResult(
        status=GenerationStatus.FAILED,
        duration_ms=80.0,
        error_type=error_type,
        error_message=error_message,
    )


def make_completed_result() -> RAGResult:
    """Build a complete successful RAG execution."""

    retrieval = make_retrieval()
    evidence = make_evidence(retrieval)

    return RAGResult(
        status=RAGExecutionStatus.COMPLETED,
        duration_ms=250.0,
        retrieval_results=retrieval,
        retrieved_evidence=evidence,
        context_assembly=make_context(evidence),
        rendered_prompt=make_prompt(),
        generation=make_generation(),
    )


class TestRAGResultSuccessfulExecution:
    """Tests for completed and incomplete orchestration outcomes."""

    def test_accepts_completed_execution(self) -> None:
        result = make_completed_result()

        assert result.status is RAGExecutionStatus.COMPLETED
        assert result.is_successful is True
        assert result.has_partial_output is False
        assert result.has_evidence is True
        assert result.has_generation_output is True
        assert result.duration_ms == 250.0

    def test_preserves_original_retrieval_order(self) -> None:
        result = make_completed_result()

        assert result.retrieval_results is not None
        assert result.retrieved_evidence is not None

        assert [
            item.chunk_id for item in result.retrieval_results
        ] == ["chunk-001", "chunk-002"]

        assert [
            item.chunk_id for item in result.retrieved_evidence
        ] == ["chunk-001", "chunk-002"]

    def test_accepts_incomplete_generation(self) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)

        result = RAGResult(
            status=RAGExecutionStatus.INCOMPLETE,
            duration_ms=300,
            retrieval_results=retrieval,
            retrieved_evidence=evidence,
            context_assembly=make_context(evidence),
            rendered_prompt=make_prompt(),
            generation=make_generation(GenerationStatus.INCOMPLETE),
        )

        assert result.is_successful is False
        assert result.has_partial_output is True
        assert result.has_generation_output is True
        assert result.generation is not None
        assert result.generation.status is GenerationStatus.INCOMPLETE

    def test_normalizes_total_duration_to_float(self) -> None:
        result = make_completed_result()

        assert isinstance(result.duration_ms, float)


class TestRAGResultNoEvidence:
    """Tests for successful retrieval/context stages without usable evidence."""

    def test_accepts_empty_retrieval(self) -> None:
        retrieval: tuple[VectorSearchResult, ...] = ()
        evidence: tuple[RetrievedEvidence, ...] = ()

        result = RAGResult(
            status=RAGExecutionStatus.NO_EVIDENCE,
            duration_ms=20,
            retrieval_results=retrieval,
            retrieved_evidence=evidence,
            context_assembly=make_context(evidence),
        )

        assert result.retrieval_results == ()
        assert result.retrieved_evidence == ()
        assert result.context_assembly is not None
        assert result.context_assembly.retrieved_count == 0
        assert result.context_assembly.selected_count == 0
        assert result.has_evidence is False
        assert result.has_generation_output is False

    def test_accepts_all_evidence_excluded_by_budget(self) -> None:
        retrieval = make_retrieval(count=2)
        evidence = make_evidence(retrieval)

        context = make_context(evidence, max_tokens=1)

        result = RAGResult(
            status=RAGExecutionStatus.NO_EVIDENCE,
            duration_ms=35,
            retrieval_results=retrieval,
            retrieved_evidence=evidence,
            context_assembly=context,
        )

        assert result.context_assembly is not None
        assert result.context_assembly.retrieved_count == 2
        assert result.context_assembly.selected_count == 0
        assert result.context_assembly.excluded_count == 2
        assert result.has_evidence is False

    def test_rejects_no_evidence_when_context_selected_items(self) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)

        with pytest.raises(ValueError, match="select no evidence"):
            RAGResult(
                status=RAGExecutionStatus.NO_EVIDENCE,
                duration_ms=20,
                retrieval_results=retrieval,
                retrieved_evidence=evidence,
                context_assembly=make_context(evidence),
            )

    def test_rejects_prompt_when_no_evidence_was_selected(self) -> None:
        retrieval: tuple[VectorSearchResult, ...] = ()
        evidence: tuple[RetrievedEvidence, ...] = ()

        with pytest.raises(ValueError, match="must be absent"):
            RAGResult(
                status=RAGExecutionStatus.NO_EVIDENCE,
                duration_ms=20,
                retrieval_results=retrieval,
                retrieved_evidence=evidence,
                context_assembly=make_context(evidence),
                rendered_prompt=make_prompt(),
            )


class TestRAGResultFailurePreservation:
    """Tests for stage-specific operational failures."""

    def test_retrieval_failure_without_results(self) -> None:
        result = RAGResult(
            status=RAGExecutionStatus.FAILED,
            duration_ms=10,
            failure_stage=RAGFailureStage.RETRIEVAL,
            error_type="VectorStoreUnavailableError",
            error_message="The vector store is unavailable.",
        )

        assert result.status is RAGExecutionStatus.FAILED
        assert result.retrieval_results is None
        assert result.retrieved_evidence is None
        assert result.context_assembly is None

    def test_retrieval_failure_preserves_raw_results(self) -> None:
        retrieval = make_retrieval()

        result = RAGResult(
            status=RAGExecutionStatus.FAILED,
            duration_ms=15,
            retrieval_results=retrieval,
            failure_stage=RAGFailureStage.RETRIEVAL,
            error_type="EvidenceSnapshotError",
            error_message="Evidence metadata could not be snapshotted.",
        )

        assert result.retrieval_results == retrieval
        assert result.retrieved_evidence is None
        assert result.context_assembly is None

    def test_context_failure_preserves_retrieval_and_evidence(self) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)

        result = RAGResult(
            status=RAGExecutionStatus.FAILED,
            duration_ms=40,
            retrieval_results=retrieval,
            retrieved_evidence=evidence,
            failure_stage=RAGFailureStage.CONTEXT_ASSEMBLY,
            error_type="TokenCounterUnavailableError",
            error_message="The token counter is unavailable.",
        )

        assert result.retrieval_results == retrieval
        assert result.retrieved_evidence == evidence
        assert result.context_assembly is None

    def test_prompt_failure_preserves_context(self) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)
        context = make_context(evidence)

        result = RAGResult(
            status=RAGExecutionStatus.FAILED,
            duration_ms=60,
            retrieval_results=retrieval,
            retrieved_evidence=evidence,
            context_assembly=context,
            failure_stage=RAGFailureStage.PROMPT_CONSTRUCTION,
            error_type="PromptConstructionError",
            error_message="A required prompt variable is missing.",
        )

        assert result.context_assembly is context
        assert result.rendered_prompt is None
        assert result.generation is None

    def test_generation_failure_preserves_all_prior_artifacts(self) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)
        context = make_context(evidence)
        prompt = make_prompt()

        failed_generation = make_failed_generation()

        result = RAGResult(
            status=RAGExecutionStatus.FAILED,
            duration_ms=400,
            retrieval_results=retrieval,
            retrieved_evidence=evidence,
            context_assembly=context,
            rendered_prompt=prompt,
            generation=failed_generation,
            failure_stage=RAGFailureStage.GENERATION,
            error_type=failed_generation.error_type,
            error_message=failed_generation.error_message,
        )

        assert result.retrieval_results == retrieval
        assert result.retrieved_evidence == evidence
        assert result.context_assembly is context
        assert result.rendered_prompt is prompt
        assert result.generation is failed_generation
        assert result.has_evidence is True
        assert result.has_generation_output is False

    def test_rejects_context_failure_without_retrieval(self) -> None:
        with pytest.raises(ValueError, match="retrieval results"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=10,
                failure_stage=RAGFailureStage.CONTEXT_ASSEMBLY,
                error_type="RuntimeError",
                error_message="Context assembly failed.",
            )

    def test_rejects_prompt_failure_without_context(self) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)

        with pytest.raises(ValueError, match="context assembly"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=10,
                retrieval_results=retrieval,
                retrieved_evidence=evidence,
                failure_stage=RAGFailureStage.PROMPT_CONSTRUCTION,
                error_type="RuntimeError",
                error_message="Prompt construction failed.",
            )

    def test_rejects_generation_failure_without_rendered_prompt(self) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)

        with pytest.raises(ValueError, match="rendered prompt"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=10,
                retrieval_results=retrieval,
                retrieved_evidence=evidence,
                context_assembly=make_context(evidence),
                generation=make_failed_generation(),
                failure_stage=RAGFailureStage.GENERATION,
                error_type="ProviderUnavailableError",
                error_message="The provider is unavailable.",
            )

    def test_rejects_generation_failure_with_completed_generation(self) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)

        with pytest.raises(ValueError, match="failed GenerationResult"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=10,
                retrieval_results=retrieval,
                retrieved_evidence=evidence,
                context_assembly=make_context(evidence),
                rendered_prompt=make_prompt(),
                generation=make_generation(),
                failure_stage=RAGFailureStage.GENERATION,
                error_type="RuntimeError",
                error_message="Generation failed.",
            )

    def test_rejects_generation_failure_with_mismatched_diagnostics(self) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)
        failed_generation = make_failed_generation()

        with pytest.raises(ValueError, match="error_message values must match"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=10,
                retrieval_results=retrieval,
                retrieved_evidence=evidence,
                context_assembly=make_context(evidence),
                rendered_prompt=make_prompt(),
                generation=failed_generation,
                failure_stage=RAGFailureStage.GENERATION,
                error_type=failed_generation.error_type,
                error_message="Different diagnostic message.",
            )


class TestRAGResultArtifactConsistency:
    """Tests for cross-stage consistency and invalid state combinations."""

    def test_rejects_evidence_without_retrieval_results(self) -> None:
        evidence = make_evidence(make_retrieval())

        with pytest.raises(ValueError, match="require successful retrieval"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=10,
                retrieved_evidence=evidence,
                failure_stage=RAGFailureStage.RETRIEVAL,
                error_type="RuntimeError",
                error_message="Snapshot operation failed.",
            )

    def test_rejects_retrieval_and_evidence_count_mismatch(self) -> None:
        retrieval = make_retrieval(count=2)
        evidence = make_evidence(retrieval[:1])

        with pytest.raises(ValueError, match="same number of items"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=10,
                retrieval_results=retrieval,
                retrieved_evidence=evidence,
                failure_stage=RAGFailureStage.CONTEXT_ASSEMBLY,
                error_type="RuntimeError",
                error_message="Context assembly failed.",
            )

    def test_rejects_mismatched_retrieval_and_evidence_ids(self) -> None:
        retrieval = make_retrieval(count=1)
        different_evidence = make_evidence(
            (make_search_result(chunk_id="different-chunk"),)
        )

        with pytest.raises(ValueError, match="chunk IDs must match"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=10,
                retrieval_results=retrieval,
                retrieved_evidence=different_evidence,
                failure_stage=RAGFailureStage.CONTEXT_ASSEMBLY,
                error_type="RuntimeError",
                error_message="Context assembly failed.",
            )

    def test_rejects_context_count_mismatch(self) -> None:
        retrieval = make_retrieval(count=2)
        evidence = make_evidence(retrieval)
        context = make_context(evidence[:1])

        with pytest.raises(ValueError, match="retrieved_count"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=10,
                retrieval_results=retrieval,
                retrieved_evidence=evidence,
                context_assembly=context,
                failure_stage=RAGFailureStage.PROMPT_CONSTRUCTION,
                error_type="RuntimeError",
                error_message="Prompt construction failed.",
            )

    def test_rejects_non_tuple_retrieval_results(self) -> None:
        with pytest.raises(TypeError, match="must be a tuple"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=10,
                retrieval_results=list(make_retrieval()),  # type: ignore[arg-type]
                failure_stage=RAGFailureStage.RETRIEVAL,
                error_type="RuntimeError",
                error_message="Retrieval failed.",
            )

    def test_rejects_invalid_retrieval_item(self) -> None:
        with pytest.raises(TypeError, match="VectorSearchResult"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=10,
                retrieval_results=("invalid",),  # type: ignore[arg-type]
                failure_stage=RAGFailureStage.RETRIEVAL,
                error_type="RuntimeError",
                error_message="Retrieval failed.",
            )

    def test_rejects_non_finite_duration(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=float("inf"),
                failure_stage=RAGFailureStage.RETRIEVAL,
                error_type="RuntimeError",
                error_message="Retrieval failed.",
            )

    def test_rejects_negative_duration(self) -> None:
        with pytest.raises(ValueError, match="cannot be negative"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=-1,
                failure_stage=RAGFailureStage.RETRIEVAL,
                error_type="RuntimeError",
                error_message="Retrieval failed.",
            )

    def test_rejects_missing_failure_stage(self) -> None:
        with pytest.raises(ValueError, match="requires failure_stage"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=10,
                error_type="RuntimeError",
                error_message="Retrieval failed.",
            )

    def test_rejects_missing_failure_diagnostics(self) -> None:
        with pytest.raises(ValueError, match="requires error_type"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=10,
                failure_stage=RAGFailureStage.RETRIEVAL,
            )

    def test_rejects_failure_diagnostics_on_completed_result(self) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)

        with pytest.raises(ValueError, match="cannot contain failure"):
            RAGResult(
                status=RAGExecutionStatus.COMPLETED,
                duration_ms=100,
                retrieval_results=retrieval,
                retrieved_evidence=evidence,
                context_assembly=make_context(evidence),
                rendered_prompt=make_prompt(),
                generation=make_generation(),
                error_type="RuntimeError",
            )

    def test_rejects_generation_status_mismatch(self) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)

        with pytest.raises(ValueError, match="must match"):
            RAGResult(
                status=RAGExecutionStatus.COMPLETED,
                duration_ms=100,
                retrieval_results=retrieval,
                retrieved_evidence=evidence,
                context_assembly=make_context(evidence),
                rendered_prompt=make_prompt(),
                generation=make_generation(GenerationStatus.INCOMPLETE),
            )

    def test_rejects_prompt_stage_failure_without_selected_evidence(self) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)
        context = make_context(evidence, max_tokens=1)

        with pytest.raises(ValueError, match="require selected evidence"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=100,
                retrieval_results=retrieval,
                retrieved_evidence=evidence,
                context_assembly=context,
                failure_stage=RAGFailureStage.PROMPT_CONSTRUCTION,
                error_type="RuntimeError",
                error_message="Prompt construction failed.",
            )

    def test_rejects_generation_stage_failure_without_selected_evidence(
        self,
    ) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)
        context = make_context(evidence, max_tokens=1)

        with pytest.raises(ValueError, match="require selected evidence"):
            RAGResult(
                status=RAGExecutionStatus.FAILED,
                duration_ms=100,
                retrieval_results=retrieval,
                retrieved_evidence=evidence,
                context_assembly=context,
                rendered_prompt=make_prompt(),
                generation=make_failed_generation(),
                failure_stage=RAGFailureStage.GENERATION,
                error_type="ProviderUnavailableError",
                error_message="The generation provider is unavailable.",
            )
