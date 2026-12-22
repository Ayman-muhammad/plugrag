"""Unit tests for application-to-API RAG response mapping.

These tests exercise the public response boundary using real immutable
application and domain contracts. They intentionally avoid mocking the
models being translated.
"""

from __future__ import annotations

import pytest

from plugrag.api.response_mappers import (
    _to_json_value,
    to_rag_query_response,
)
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
    TokenUsage,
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
    metadata: dict[str, object] | None = None,
) -> VectorSearchResult:
    """Create a real vector-search result with valid provenance."""

    chunk = Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        source=source,
        content=content,
        chunk_index=chunk_index,
        start_char=0,
        end_char=len(content),
        metadata=(
            {"section": "introduction"}
            if metadata is None
            else metadata
        ),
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
    *,
    metadata: dict[str, object] | None = None,
) -> tuple[VectorSearchResult, ...]:
    """Create deterministic ordered retrieval results."""

    return tuple(
        make_search_result(
            chunk_id=f"chunk-{index:03d}",
            content=f"Evidence passage {index}.",
            chunk_index=index,
            metadata=metadata,
        )
        for index in range(1, count + 1)
    )


def make_evidence(
    results: tuple[VectorSearchResult, ...],
) -> tuple[RetrievedEvidence, ...]:
    """Snapshot retrieval results into immutable evidence records."""

    return tuple(
        RetrievedEvidence.from_search_result(result)
        for result in results
    )


def make_context(
    evidence: tuple[RetrievedEvidence, ...],
    *,
    max_tokens: int = 10_000,
):
    """Assemble evidence using the actual application service."""

    service = ContextAssemblyService(CharacterTokenCounter())

    return service.assemble(
        evidence,
        ContextAssemblyPolicy(
            max_tokens=max_tokens,
            include_provenance=False,
        ),
    )


def make_prompt() -> RenderedPrompt:
    """Create a valid rendered prompt."""

    return RenderedPrompt(
        template_id="grounded-answer",
        template_version="1.0.0",
        prompt="Answer using the supplied evidence.",
        system_instruction="Use only the supplied evidence.",
    )


def make_generation(
    status: GenerationStatus = GenerationStatus.COMPLETED,
    *,
    usage: TokenUsage | None = None,
) -> GenerationResult:
    """Create a valid completed or incomplete generation result."""

    completion_status = (
        CompletionStatus.COMPLETED
        if status is GenerationStatus.COMPLETED
        else CompletionStatus.INCOMPLETE
    )

    response = GenerationResponse(
        text=(
            "The evidence supports this answer."
            if status is GenerationStatus.COMPLETED
            else "The available evidence partially supports this answer."
        ),
        model_name="test-generation-model",
        completion_status=completion_status,
        finish_reason=(
            "stop"
            if status is GenerationStatus.COMPLETED
            else "length"
        ),
        usage=usage,
    )

    return GenerationResult(
        status=status,
        duration_ms=125.5,
        response=response,
    )


def make_failed_generation(
    error_type: str = "ProviderUnavailableError",
    error_message: str = "Internal provider diagnostic: connection refused.",
) -> GenerationResult:
    """Create a valid failed generation result."""

    return GenerationResult(
        status=GenerationStatus.FAILED,
        duration_ms=80.0,
        error_type=error_type,
        error_message=error_message,
    )


def make_completed_result(
    *,
    metadata: dict[str, object] | None = None,
    usage: TokenUsage | None = None,
) -> RAGResult:
    """Build a complete successful RAG execution."""

    retrieval = make_retrieval(metadata=metadata)
    evidence = make_evidence(retrieval)

    return RAGResult(
        status=RAGExecutionStatus.COMPLETED,
        duration_ms=250.0,
        retrieval_results=retrieval,
        retrieved_evidence=evidence,
        context_assembly=make_context(evidence),
        rendered_prompt=make_prompt(),
        generation=make_generation(usage=usage),
    )


def make_failed_result(
    stage: RAGFailureStage,
    *,
    error_type: str = "InternalProviderError",
    error_message: str = (
        "Sensitive internal diagnostic: "
        "http://localhost:11434/api/generate connection refused."
    ),
) -> RAGResult:
    """Build a valid failed RAG result for the requested pipeline stage."""

    retrieval = make_retrieval()
    evidence = make_evidence(retrieval)

    artifacts: dict[str, object] = {}

    if stage is not RAGFailureStage.RETRIEVAL:
        artifacts["retrieval_results"] = retrieval

    if stage in (
        RAGFailureStage.CONTEXT_ASSEMBLY,
        RAGFailureStage.PROMPT_CONSTRUCTION,
        RAGFailureStage.GENERATION,
    ):
        artifacts["retrieved_evidence"] = evidence

    if stage in (
        RAGFailureStage.PROMPT_CONSTRUCTION,
        RAGFailureStage.GENERATION,
    ):
        artifacts["context_assembly"] = make_context(evidence)

    if stage is RAGFailureStage.GENERATION:
        artifacts["rendered_prompt"] = make_prompt()
        failed_generation = make_failed_generation(
            error_type,
            error_message,
        )
        artifacts["generation"] = failed_generation

    return RAGResult(
        status=RAGExecutionStatus.FAILED,
        duration_ms=175.0,
        failure_stage=stage,
        error_type=error_type,
        error_message=error_message,
        **artifacts,
    )


class TestCompletedResponseMapping:
    """Mapping of completed RAG execution outcomes."""

    def test_maps_completed_result(self) -> None:
        result = make_completed_result()

        response = to_rag_query_response(result)

        assert response.status == "completed"
        assert response.duration_ms == 250.0
        assert response.answer == "The evidence supports this answer."

        assert response.generation is not None
        assert response.generation.status == "completed"
        assert response.generation.completion_status == "completed"
        assert response.generation.model_name == "test-generation-model"

        assert response.context is not None
        assert response.context.retrieved_count == 2
        assert response.context.selected_count == 2
        assert response.context.excluded_count == 0

        assert len(response.evidence) == 2
        assert response.failure is None

    def test_preserves_evidence_provenance_and_retrieval_positions(
        self,
    ) -> None:
        response = to_rag_query_response(make_completed_result())

        assert [
            item.chunk_id for item in response.evidence
        ] == ["chunk-001", "chunk-002"]

        assert [
            item.retrieval_position for item in response.evidence
        ] == [0, 1]

        first = response.evidence[0]

        assert first.document_id == "document-001"
        assert first.source == "handbook.pdf"
        assert first.score == pytest.approx(0.95)
        assert first.chunk_index == 1
        assert first.start_char == 0
        assert first.end_char == len("Evidence passage 1.")

    def test_converts_nested_immutable_metadata_to_json_values(
        self,
    ) -> None:
        metadata = {
            "section": "introduction",
            "attributes": {
                "language": "en",
                "verified": True,
                "confidence": 0.98,
            },
            "tags": ["policy", "reference"],
            "nullable": None,
        }

        response = to_rag_query_response(
            make_completed_result(metadata=metadata)
        )

        mapped_metadata = response.evidence[0].metadata

        assert mapped_metadata == metadata

        assert isinstance(mapped_metadata, dict)
        assert isinstance(mapped_metadata["attributes"], dict)
        assert isinstance(mapped_metadata["tags"], list)

        # Public response metadata must not expose immutable internal
        # mapping proxies or tuples.
        assert mapped_metadata["attributes"]["language"] == "en"
        assert mapped_metadata["tags"] == ["policy", "reference"]

    def test_preserves_provider_token_usage(self) -> None:
        usage = TokenUsage(
            input_tokens=120,
            output_tokens=45,
        )

        response = to_rag_query_response(
            make_completed_result(usage=usage)
        )

        assert response.generation is not None
        assert response.generation.usage is not None
        assert response.generation.usage.input_tokens == 120
        assert response.generation.usage.output_tokens == 45

    def test_preserves_unknown_token_usage_as_none(self) -> None:
        response = to_rag_query_response(make_completed_result())

        assert response.generation is not None
        assert response.generation.usage is None

    def test_preserves_estimated_context_accounting(self) -> None:
        response = to_rag_query_response(make_completed_result())

        assert response.context is not None
        assert response.context.counter_id == "character-estimator-v1"
        assert response.context.is_exact is False
        assert response.context.token_count > 0
        assert response.context.max_tokens == 10_000


class TestMixedEvidenceResponseMapping:
    """Mapping of partially selected and excluded retrieval evidence."""

    def test_preserves_original_positions_for_mixed_evidence(
        self,
    ) -> None:
        # The first and third items fit independently within the final
        # context budget. The second item is deliberately too large.
        #
        # The assembly service must continue after excluding the second
        # item, allowing the third item to be selected.
        retrieval = (
            make_search_result(
                chunk_id="chunk-small-001",
                content="A" * 10,
                chunk_index=0,
            ),
            make_search_result(
                chunk_id="chunk-large-002",
                content="B" * 50,
                chunk_index=1,
            ),
            make_search_result(
                chunk_id="chunk-small-003",
                content="C" * 10,
                chunk_index=2,
            ),
        )

        evidence = make_evidence(retrieval)

        context = make_context(
            evidence,
            max_tokens=25,
        )

        result = RAGResult(
            status=RAGExecutionStatus.COMPLETED,
            duration_ms=275.0,
            retrieval_results=retrieval,
            retrieved_evidence=evidence,
            context_assembly=context,
            rendered_prompt=make_prompt(),
            generation=make_generation(),
        )

        response = to_rag_query_response(result)

        assert response.status == "completed"

        assert response.context is not None
        assert response.context.retrieved_count == 3
        assert response.context.selected_count == 2
        assert response.context.excluded_count == 1

        assert [
            item.chunk_id for item in response.evidence
        ] == [
            "chunk-small-001",
            "chunk-small-003",
        ]

        assert [
            item.retrieval_position for item in response.evidence
        ] == [0, 2]

        assert len(response.excluded_evidence) == 1

        excluded = response.excluded_evidence[0]

        assert excluded.chunk_id == "chunk-large-002"
        assert excluded.retrieval_position == 1
        assert excluded.reason == "exceeds_budget"
        assert excluded.token_count > context.max_tokens

        # The mapper must not renumber selected evidence after exclusion.
        all_positions = [
            item.retrieval_position
            for item in response.evidence
        ] + [
            item.retrieval_position
            for item in response.excluded_evidence
        ]

        assert sorted(all_positions) == [0, 1, 2]


class TestMetadataConversionValidation:
    """Validation of metadata values at the JSON conversion boundary."""

    @pytest.mark.parametrize(
        "invalid_float",
        [
            float("nan"),
            float("inf"),
            float("-inf"),
        ],
        ids=[
            "nan",
            "positive-infinity",
            "negative-infinity",
        ],
    )
    def test_rejects_non_finite_floating_point_values(
        self,
        invalid_float: float,
    ) -> None:
        with pytest.raises(
            ValueError,
            match="Non-finite floating-point value",
        ):
            _to_json_value(invalid_float)

    def test_rejects_nested_non_finite_floating_point_values(
        self,
    ) -> None:
        metadata = {
            "attributes": {
                "confidence": float("nan"),
            },
        }

        with pytest.raises(
            ValueError,
            match=r"metadata\.attributes\.confidence",
        ):
            _to_json_value(metadata)

    def test_rejects_unsupported_metadata_types(self) -> None:
        with pytest.raises(
            TypeError,
            match="Unsupported metadata value",
        ):
            _to_json_value(object())

    def test_rejects_nested_unsupported_metadata_types(self) -> None:
        metadata = {
            "attributes": {
                "unsupported": object(),
            },
        }

        with pytest.raises(
            TypeError,
            match=r"metadata\.attributes\.unsupported",
        ):
            _to_json_value(metadata)

    def test_rejects_non_string_metadata_mapping_keys(self) -> None:
        metadata = {
            123: "invalid-key",
        }

        with pytest.raises(
            TypeError,
            match="Metadata key at metadata must be a string",
        ):
            _to_json_value(metadata)


class TestIncompleteResponseMapping:
    """Mapping of incomplete generation outcomes."""

    def test_preserves_partial_answer(self) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)

        result = RAGResult(
            status=RAGExecutionStatus.INCOMPLETE,
            duration_ms=300.0,
            retrieval_results=retrieval,
            retrieved_evidence=evidence,
            context_assembly=make_context(evidence),
            rendered_prompt=make_prompt(),
            generation=make_generation(GenerationStatus.INCOMPLETE),
        )

        response = to_rag_query_response(result)

        assert response.status == "incomplete"
        assert response.answer == (
            "The available evidence partially supports this answer."
        )

        assert response.generation is not None
        assert response.generation.status == "incomplete"
        assert response.generation.completion_status == "incomplete"
        assert response.generation.finish_reason == "length"

        assert response.failure is None


class TestNoEvidenceResponseMapping:
    """Mapping of successful retrieval with no usable context evidence."""

    def test_maps_empty_retrieval(self) -> None:
        empty_evidence: tuple[RetrievedEvidence, ...] = ()

        result = RAGResult(
            status=RAGExecutionStatus.NO_EVIDENCE,
            duration_ms=20.0,
            retrieval_results=(),
            retrieved_evidence=empty_evidence,
            context_assembly=make_context(empty_evidence),
        )

        response = to_rag_query_response(result)

        assert response.status == "no_evidence"
        assert response.answer is None
        assert response.generation is None
        assert response.evidence == []
        assert response.excluded_evidence == []
        assert response.failure is None

        assert response.context is not None
        assert response.context.retrieved_count == 0
        assert response.context.selected_count == 0
        assert response.context.excluded_count == 0

    def test_maps_all_evidence_excluded_by_context_budget(self) -> None:
        retrieval = make_retrieval()
        evidence = make_evidence(retrieval)

        result = RAGResult(
            status=RAGExecutionStatus.NO_EVIDENCE,
            duration_ms=35.0,
            retrieval_results=retrieval,
            retrieved_evidence=evidence,
            context_assembly=make_context(
                evidence,
                max_tokens=1,
            ),
        )

        response = to_rag_query_response(result)

        assert response.status == "no_evidence"
        assert response.answer is None
        assert response.generation is None
        assert response.evidence == []

        assert response.context is not None
        assert response.context.retrieved_count == 2
        assert response.context.selected_count == 0
        assert response.context.excluded_count == 2

        assert [
            item.retrieval_position
            for item in response.excluded_evidence
        ] == [0, 1]

        assert all(
            item.reason == "exceeds_budget"
            for item in response.excluded_evidence
        )


class TestFailedResponseMapping:
    """Mapping and sanitization of operational pipeline failures."""

    @pytest.mark.parametrize(
        ("stage", "expected_stage"),
        [
            (RAGFailureStage.RETRIEVAL, "retrieval"),
            (RAGFailureStage.CONTEXT_ASSEMBLY, "context_assembly"),
            (RAGFailureStage.PROMPT_CONSTRUCTION, "prompt_construction"),
            (RAGFailureStage.GENERATION, "generation"),
        ],
    )
    def test_maps_each_failure_stage(
        self,
        stage: RAGFailureStage,
        expected_stage: str,
    ) -> None:
        result = make_failed_result(stage)

        response = to_rag_query_response(result)

        assert response.status == "failed"
        assert response.answer is None
        assert response.failure is not None
        assert response.failure.stage == expected_stage
        assert response.failure.code == "rag_operation_failed"

    @pytest.mark.parametrize(
        "stage",
        [
            RAGFailureStage.RETRIEVAL,
            RAGFailureStage.CONTEXT_ASSEMBLY,
            RAGFailureStage.PROMPT_CONSTRUCTION,
            RAGFailureStage.GENERATION,
        ],
    )
    def test_never_exposes_raw_internal_failure_diagnostics(
        self,
        stage: RAGFailureStage,
    ) -> None:
        internal_message = (
            "Sensitive internal diagnostic: "
            "http://localhost:11434/api/generate connection refused."
        )

        response = to_rag_query_response(
            make_failed_result(
                stage,
                error_message=internal_message,
            )
        )

        assert response.failure is not None
        assert response.failure.message != internal_message
        assert "localhost" not in response.model_dump_json()
        assert "connection refused" not in response.model_dump_json()
        assert "InternalProviderError" not in response.model_dump_json()

    def test_retrieval_failure_does_not_expose_unclassified_raw_results(
        self,
    ) -> None:
        result = make_failed_result(RAGFailureStage.RETRIEVAL)

        response = to_rag_query_response(result)

        assert response.status == "failed"
        assert response.context is None
        assert response.evidence == []
        assert response.excluded_evidence == []
        assert response.generation is None

    def test_context_failure_does_not_expose_unclassified_evidence(
        self,
    ) -> None:
        result = make_failed_result(RAGFailureStage.CONTEXT_ASSEMBLY)

        response = to_rag_query_response(result)

        assert response.status == "failed"
        assert response.context is None
        assert response.evidence == []
        assert response.excluded_evidence == []
        assert response.generation is None

    def test_prompt_failure_preserves_completed_context_accounting(
        self,
    ) -> None:
        result = make_failed_result(
            RAGFailureStage.PROMPT_CONSTRUCTION
        )

        response = to_rag_query_response(result)

        assert response.status == "failed"
        assert response.context is not None
        assert response.context.selected_count == 2
        assert len(response.evidence) == 2
        assert response.generation is None

    def test_generation_failure_preserves_upstream_artifacts(
        self,
    ) -> None:
        result = make_failed_result(RAGFailureStage.GENERATION)

        response = to_rag_query_response(result)

        assert response.status == "failed"
        assert response.context is not None
        assert response.context.selected_count == 2
        assert len(response.evidence) == 2

        assert response.generation is not None
        assert response.generation.status == "failed"
        assert response.generation.model_name is None
        assert response.generation.completion_status is None
        assert response.generation.usage is None

        assert response.answer is None
        assert response.failure is not None
        assert response.failure.stage == "generation"


class TestResponseMapperInputValidation:
    """Input validation at the API mapping boundary."""

    @pytest.mark.parametrize(
        "invalid_result",
        [
            None,
            {},
            "not-a-rag-result",
            object(),
        ],
    )
    def test_rejects_non_rag_result_input(
        self,
        invalid_result: object,
    ) -> None:
        with pytest.raises(
            TypeError,
            match="result must be a RAGResult instance",
        ):
            to_rag_query_response(invalid_result)  # type: ignore[arg-type]
