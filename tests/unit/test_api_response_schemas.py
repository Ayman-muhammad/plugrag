"""Unit tests for the public PlugRAG API response schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from plugrag.api.response_schemas import (
    ContextAccountingResponse,
    EvidenceResponse,
    ExcludedEvidenceResponse,
    FailureResponse,
    GenerationMetadataResponse,
    GenerationUsageResponse,
    RAGQueryResponse,
)

# ---------------------------------------------------------------------------
# Reusable valid response fixtures
# ---------------------------------------------------------------------------


def make_context(
    *,
    retrieved_count: int = 2,
    selected_count: int = 1,
    excluded_count: int = 1,
    token_count: int = 120,
    max_tokens: int = 500,
) -> ContextAccountingResponse:
    """Construct a valid context-accounting response."""

    return ContextAccountingResponse(
        token_count=token_count,
        max_tokens=max_tokens,
        counter_id="test-estimator-v1",
        is_exact=False,
        retrieved_count=retrieved_count,
        selected_count=selected_count,
        excluded_count=excluded_count,
    )


def make_evidence(
    *,
    retrieval_position: int = 0,
) -> EvidenceResponse:
    """Construct a valid evidence response."""

    return EvidenceResponse(
        chunk_id="chunk-001",
        document_id="document-001",
        source="handbook.pdf",
        content="PlugRAG uses modular application services.",
        score=0.92,
        chunk_index=0,
        start_char=0,
        end_char=43,
        retrieval_position=retrieval_position,
        metadata={
            "section": "Architecture",
            "page": 4,
            "tags": ["rag", "architecture"],
            "attributes": {
                "verified": True,
                "confidence": 0.98,
            },
        },
    )


def make_excluded_evidence(
    *,
    retrieval_position: int = 1,
) -> ExcludedEvidenceResponse:
    """Construct a valid excluded-evidence response."""

    return ExcludedEvidenceResponse(
        chunk_id="chunk-002",
        retrieval_position=retrieval_position,
        reason="exceeds_budget",
        token_count=350,
    )


def make_generation(
    *,
    status: str = "completed",
) -> GenerationMetadataResponse:
    """Construct valid generation metadata for the requested status."""

    if status == "failed":
        return GenerationMetadataResponse(
            status="failed",
            duration_ms=15.0,
        )

    return GenerationMetadataResponse(
        status=status,
        duration_ms=250.0,
        model_name="qwen2.5:0.5b",
        completion_status=status,
        finish_reason="stop" if status == "completed" else "length",
        usage=GenerationUsageResponse(
            input_tokens=120,
            output_tokens=45,
        ),
    )


def make_completed_response() -> RAGQueryResponse:
    """Construct a complete successful RAG response."""

    return RAGQueryResponse(
        status="completed",
        duration_ms=300.0,
        answer="PlugRAG uses modular application services.",
        generation=make_generation(),
        evidence=[make_evidence()],
        excluded_evidence=[make_excluded_evidence()],
        context=make_context(),
    )


def make_empty_context() -> ContextAccountingResponse:
    """Construct valid context accounting for an empty retrieval result."""

    return ContextAccountingResponse(
        token_count=0,
        max_tokens=500,
        counter_id="test-estimator-v1",
        is_exact=False,
        retrieved_count=0,
        selected_count=0,
        excluded_count=0,
    )


# ---------------------------------------------------------------------------
# Context accounting
# ---------------------------------------------------------------------------


class TestContextAccountingResponse:
    """Validate context token measurements and evidence accounting."""

    def test_accepts_valid_context_accounting(self) -> None:
        result = make_context()

        assert result.token_count == 120
        assert result.max_tokens == 500
        assert result.counter_id == "test-estimator-v1"
        assert result.is_exact is False

    def test_accepts_exact_token_measurement(self) -> None:
        result = ContextAccountingResponse(
            token_count=100,
            max_tokens=500,
            counter_id="tokenizer-v1",
            is_exact=True,
            retrieved_count=1,
            selected_count=1,
            excluded_count=0,
        )

        assert result.is_exact is True

    def test_rejects_inconsistent_evidence_counts(self) -> None:
        with pytest.raises(ValidationError, match="retrieved_count"):
            make_context(
                retrieved_count=3,
                selected_count=1,
                excluded_count=1,
            )

    def test_rejects_token_count_above_budget(self) -> None:
        with pytest.raises(ValidationError, match="cannot exceed"):
            make_context(
                token_count=501,
                max_tokens=500,
            )

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("token_count", -1),
            ("max_tokens", -1),
            ("retrieved_count", -1),
            ("selected_count", -1),
            ("excluded_count", -1),
        ],
    )
    def test_rejects_negative_accounting_values(
        self,
        field: str,
        value: int,
    ) -> None:
        values = {
            "token_count": 120,
            "max_tokens": 500,
            "counter_id": "test-v1",
            "is_exact": False,
            "retrieved_count": 2,
            "selected_count": 1,
            "excluded_count": 1,
        }
        values[field] = value

        with pytest.raises(ValidationError):
            ContextAccountingResponse(**values)


# ---------------------------------------------------------------------------
# Evidence and provenance
# ---------------------------------------------------------------------------


class TestEvidenceResponse:
    """Validate evidence provenance and metadata representation."""

    def test_accepts_valid_evidence(self) -> None:
        result = make_evidence()

        assert result.chunk_id == "chunk-001"
        assert result.document_id == "document-001"
        assert result.source == "handbook.pdf"
        assert result.retrieval_position == 0

    def test_preserves_nested_json_metadata(self) -> None:
        result = make_evidence()

        assert result.metadata["section"] == "Architecture"
        assert result.metadata["page"] == 4
        assert result.metadata["tags"] == ["rag", "architecture"]
        assert result.metadata["attributes"] == {
            "verified": True,
            "confidence": 0.98,
        }

    def test_rejects_invalid_character_offsets(self) -> None:
        with pytest.raises(ValidationError, match="end_char"):
            EvidenceResponse(
                chunk_id="chunk-001",
                document_id="document-001",
                source="handbook.pdf",
                content="Example evidence.",
                score=0.9,
                chunk_index=0,
                start_char=20,
                end_char=10,
                retrieval_position=0,
            )

    def test_rejects_negative_retrieval_position(self) -> None:
        with pytest.raises(ValidationError):
            make_evidence(retrieval_position=-1)

    def test_rejects_empty_required_provenance(self) -> None:
        with pytest.raises(ValidationError):
            EvidenceResponse(
                chunk_id="",
                document_id="document-001",
                source="handbook.pdf",
                content="Example evidence.",
                score=0.9,
                chunk_index=0,
                start_char=0,
                end_char=10,
                retrieval_position=0,
            )

    def test_rejects_non_json_metadata(self) -> None:
        with pytest.raises(ValidationError):
            EvidenceResponse(
                chunk_id="chunk-001",
                document_id="document-001",
                source="handbook.pdf",
                content="Example evidence.",
                score=0.9,
                chunk_index=0,
                start_char=0,
                end_char=10,
                retrieval_position=0,
                metadata={"unsupported": object()},
            )


class TestExcludedEvidenceResponse:
    """Validate the public representation of excluded evidence."""

    def test_accepts_valid_exclusion(self) -> None:
        result = make_excluded_evidence()

        assert result.chunk_id == "chunk-002"
        assert result.reason == "exceeds_budget"
        assert result.token_count == 350

    def test_rejects_unsupported_exclusion_reason(self) -> None:
        with pytest.raises(ValidationError):
            ExcludedEvidenceResponse(
                chunk_id="chunk-002",
                retrieval_position=1,
                reason="duplicate",
                token_count=100,
            )


# ---------------------------------------------------------------------------
# Generation metadata
# ---------------------------------------------------------------------------


class TestGenerationMetadataResponse:
    """Validate generation completion and failure representations."""

    def test_accepts_completed_generation(self) -> None:
        result = make_generation(status="completed")

        assert result.status == "completed"
        assert result.completion_status == "completed"
        assert result.model_name == "qwen2.5:0.5b"

    def test_accepts_incomplete_generation(self) -> None:
        result = make_generation(status="incomplete")

        assert result.status == "incomplete"
        assert result.completion_status == "incomplete"

    def test_accepts_failed_generation_without_response_metadata(self) -> None:
        result = make_generation(status="failed")

        assert result.status == "failed"
        assert result.model_name is None
        assert result.completion_status is None
        assert result.usage is None

    def test_rejects_completed_generation_with_incomplete_completion(self) -> None:
        with pytest.raises(ValidationError, match="completed completion_status"):
            GenerationMetadataResponse(
                status="completed",
                duration_ms=100.0,
                model_name="qwen2.5:0.5b",
                completion_status="incomplete",
            )

    def test_rejects_successful_generation_without_model_name(self) -> None:
        with pytest.raises(ValidationError, match="model_name"):
            GenerationMetadataResponse(
                status="completed",
                duration_ms=100.0,
                completion_status="completed",
            )

    def test_rejects_failed_generation_with_model_metadata(self) -> None:
        with pytest.raises(ValidationError, match="Failed generation"):
            GenerationMetadataResponse(
                status="failed",
                duration_ms=100.0,
                model_name="qwen2.5:0.5b",
            )

    def test_rejects_negative_token_usage(self) -> None:
        with pytest.raises(ValidationError):
            GenerationUsageResponse(input_tokens=-1)

    def test_preserves_unknown_token_usage(self) -> None:
        result = GenerationUsageResponse(
            input_tokens=None,
            output_tokens=20,
        )

        assert result.input_tokens is None
        assert result.output_tokens == 20


# ---------------------------------------------------------------------------
# Sanitized failures
# ---------------------------------------------------------------------------


class TestFailureResponse:
    """Validate safe public failure information."""

    def test_uses_safe_default_message(self) -> None:
        result = FailureResponse(stage="retrieval")

        assert result.code == "rag_operation_failed"
        assert result.message == (
            "The RAG operation could not be completed."
        )

    @pytest.mark.parametrize(
        "stage",
        [
            "retrieval",
            "context_assembly",
            "prompt_construction",
            "generation",
        ],
    )
    def test_accepts_supported_failure_stages(self, stage: str) -> None:
        result = FailureResponse(stage=stage)

        assert result.stage == stage

    def test_rejects_unknown_failure_stage(self) -> None:
        with pytest.raises(ValidationError):
            FailureResponse(stage="database")


# ---------------------------------------------------------------------------
# Overall RAG response contract
# ---------------------------------------------------------------------------


class TestRAGQueryResponse:
    """Validate cross-field consistency for all RAG execution outcomes."""

    def test_accepts_completed_response(self) -> None:
        result = make_completed_response()

        assert result.status == "completed"
        assert result.answer is not None
        assert result.generation is not None
        assert result.context is not None

    def test_accepts_incomplete_response_with_partial_answer(self) -> None:
        result = RAGQueryResponse(
            status="incomplete",
            duration_ms=300.0,
            answer="Partial generated answer.",
            generation=make_generation(status="incomplete"),
            evidence=[make_evidence()],
            excluded_evidence=[make_excluded_evidence()],
            context=make_context(),
        )

        assert result.status == "incomplete"
        assert result.answer == "Partial generated answer."

    def test_accepts_no_evidence_response(self) -> None:
        result = RAGQueryResponse(
            status="no_evidence",
            duration_ms=50.0,
            context=make_empty_context(),
        )

        assert result.status == "no_evidence"
        assert result.answer is None
        assert result.generation is None

    def test_accepts_retrieval_failure_without_downstream_artifacts(self) -> None:
        result = RAGQueryResponse(
            status="failed",
            duration_ms=25.0,
            failure=FailureResponse(stage="retrieval"),
        )

        assert result.status == "failed"
        assert result.context is None
        assert result.answer is None
        assert result.generation is None

    def test_accepts_context_failure_without_assembled_context(self) -> None:
        result = RAGQueryResponse(
            status="failed",
            duration_ms=75.0,
            failure=FailureResponse(stage="context_assembly"),
        )

        assert result.status == "failed"
        assert result.context is None
        assert result.evidence == []
        assert result.excluded_evidence == []

    def test_accepts_prompt_failure_with_preserved_context(self) -> None:
        result = RAGQueryResponse(
            status="failed",
            duration_ms=100.0,
            context=make_context(),
            evidence=[make_evidence()],
            excluded_evidence=[make_excluded_evidence()],
            failure=FailureResponse(stage="prompt_construction"),
        )

        assert result.status == "failed"
        assert result.context is not None
        assert len(result.evidence) == 1
        assert result.generation is None

    def test_accepts_generation_failure_with_preserved_evidence(self) -> None:
        result = RAGQueryResponse(
            status="failed",
            duration_ms=300.0,
            generation=make_generation(status="failed"),
            evidence=[make_evidence()],
            excluded_evidence=[make_excluded_evidence()],
            context=make_context(),
            failure=FailureResponse(stage="generation"),
        )

        assert result.status == "failed"
        assert result.generation is not None
        assert result.generation.status == "failed"

    def test_rejects_retrieval_failure_with_downstream_artifacts(self) -> None:
        with pytest.raises(ValidationError, match="Retrieval failures"):
            RAGQueryResponse(
                status="failed",
                duration_ms=100.0,
                context=make_context(),
                evidence=[make_evidence()],
                excluded_evidence=[make_excluded_evidence()],
                failure=FailureResponse(stage="retrieval"),
            )

    def test_rejects_context_failure_with_context_accounting(self) -> None:
        with pytest.raises(
            ValidationError,
            match="Context-assembly failures cannot expose",
        ):
            RAGQueryResponse(
                status="failed",
                duration_ms=75.0,
                context=make_context(),
                evidence=[make_evidence()],
                excluded_evidence=[make_excluded_evidence()],
                failure=FailureResponse(stage="context_assembly"),
            )

    def test_rejects_context_failure_with_evidence_without_context(self) -> None:
        with pytest.raises(ValidationError, match="require context accounting"):
            RAGQueryResponse(
                status="failed",
                duration_ms=75.0,
                evidence=[make_evidence()],
                failure=FailureResponse(stage="context_assembly"),
            )

    def test_rejects_prompt_failure_without_context(self) -> None:
        with pytest.raises(
            ValidationError,
            match="require completed context accounting",
        ):
            RAGQueryResponse(
                status="failed",
                duration_ms=100.0,
                failure=FailureResponse(stage="prompt_construction"),
            )

    def test_rejects_prompt_failure_without_selected_evidence(self) -> None:
        empty_selected_context = ContextAccountingResponse(
            token_count=0,
            max_tokens=500,
            counter_id="test-v1",
            is_exact=False,
            retrieved_count=1,
            selected_count=0,
            excluded_count=1,
        )

        with pytest.raises(
            ValidationError,
            match="require selected evidence",
        ):
            RAGQueryResponse(
                status="failed",
                duration_ms=100.0,
                context=empty_selected_context,
                excluded_evidence=[
                    make_excluded_evidence(retrieval_position=0)
                ],
                failure=FailureResponse(stage="prompt_construction"),
            )

    def test_rejects_generation_failure_without_context(self) -> None:
        with pytest.raises(
            ValidationError,
            match="require completed context accounting",
        ):
            RAGQueryResponse(
                status="failed",
                duration_ms=100.0,
                generation=make_generation(status="failed"),
                failure=FailureResponse(stage="generation"),
            )

    def test_rejects_generation_failure_without_selected_evidence(self) -> None:
        empty_selected_context = ContextAccountingResponse(
            token_count=0,
            max_tokens=500,
            counter_id="test-v1",
            is_exact=False,
            retrieved_count=1,
            selected_count=0,
            excluded_count=1,
        )

        with pytest.raises(
            ValidationError,
            match="require selected evidence",
        ):
            RAGQueryResponse(
                status="failed",
                duration_ms=100.0,
                generation=make_generation(status="failed"),
                context=empty_selected_context,
                excluded_evidence=[
                    make_excluded_evidence(retrieval_position=0)
                ],
                failure=FailureResponse(stage="generation"),
            )

    def test_rejects_generation_failure_without_generation_metadata(self) -> None:
        with pytest.raises(
            ValidationError,
            match="Generation-stage failures require failed generation",
        ):
            RAGQueryResponse(
                status="failed",
                duration_ms=300.0,
                context=make_context(),
                evidence=[make_evidence()],
                excluded_evidence=[make_excluded_evidence()],
                failure=FailureResponse(stage="generation"),
            )

    def test_rejects_earlier_failure_with_generation_metadata(self) -> None:
        with pytest.raises(
            ValidationError,
            match="Failures before generation cannot contain generation",
        ):
            RAGQueryResponse(
                status="failed",
                duration_ms=300.0,
                generation=make_generation(status="failed"),
                context=make_context(),
                evidence=[make_evidence()],
                excluded_evidence=[make_excluded_evidence()],
                failure=FailureResponse(stage="prompt_construction"),
            )

    def test_rejects_completed_response_without_generation(self) -> None:
        with pytest.raises(ValidationError, match="generation"):
            RAGQueryResponse(
                status="completed",
                duration_ms=100.0,
                answer="An answer.",
                context=make_context(),
                evidence=[make_evidence()],
                excluded_evidence=[make_excluded_evidence()],
            )

    def test_rejects_completed_response_without_answer(self) -> None:
        with pytest.raises(ValidationError, match="answer"):
            RAGQueryResponse(
                status="completed",
                duration_ms=100.0,
                generation=make_generation(),
                context=make_context(),
                evidence=[make_evidence()],
                excluded_evidence=[make_excluded_evidence()],
            )

    def test_rejects_status_mismatch_between_rag_and_generation(self) -> None:
        with pytest.raises(ValidationError, match="statuses must match"):
            RAGQueryResponse(
                status="completed",
                duration_ms=300.0,
                answer="An answer.",
                generation=make_generation(status="incomplete"),
                evidence=[make_evidence()],
                excluded_evidence=[make_excluded_evidence()],
                context=make_context(),
            )

    def test_rejects_no_evidence_with_selected_evidence(self) -> None:
        with pytest.raises(ValidationError, match="zero selected evidence"):
            RAGQueryResponse(
                status="no_evidence",
                duration_ms=50.0,
                context=make_context(),
                evidence=[make_evidence()],
                excluded_evidence=[make_excluded_evidence()],
            )

    def test_rejects_no_evidence_with_generation(self) -> None:
        with pytest.raises(ValidationError, match="generated output"):
            RAGQueryResponse(
                status="no_evidence",
                duration_ms=50.0,
                generation=make_generation(),
                context=make_empty_context(),
            )

    def test_rejects_failed_response_without_failure_details(self) -> None:
        with pytest.raises(ValidationError, match="failure information"):
            RAGQueryResponse(
                status="failed",
                duration_ms=100.0,
            )

    def test_rejects_failed_response_with_answer(self) -> None:
        with pytest.raises(ValidationError, match="cannot expose a successful answer"):
            RAGQueryResponse(
                status="failed",
                duration_ms=300.0,
                answer="This answer must not be exposed.",
                failure=FailureResponse(stage="retrieval"),
            )

    def test_rejects_failed_response_with_successful_generation(self) -> None:
        with pytest.raises(ValidationError, match="cannot contain successful"):
            RAGQueryResponse(
                status="failed",
                duration_ms=300.0,
                generation=make_generation(),
                context=make_context(),
                evidence=[make_evidence()],
                excluded_evidence=[make_excluded_evidence()],
                failure=FailureResponse(stage="generation"),
            )

    def test_rejects_failure_information_on_completed_response(self) -> None:
        with pytest.raises(ValidationError, match="Non-failed"):
            RAGQueryResponse(
                status="completed",
                duration_ms=300.0,
                answer="An answer.",
                generation=make_generation(),
                evidence=[make_evidence()],
                excluded_evidence=[make_excluded_evidence()],
                context=make_context(),
                failure=FailureResponse(stage="generation"),
            )

    def test_rejects_evidence_without_context_accounting(self) -> None:
        with pytest.raises(ValidationError, match="require context accounting"):
            RAGQueryResponse(
                status="failed",
                duration_ms=100.0,
                evidence=[make_evidence()],
                failure=FailureResponse(stage="context_assembly"),
            )

    def test_rejects_duplicate_retrieval_positions(self) -> None:
        with pytest.raises(ValidationError, match="must be unique"):
            RAGQueryResponse(
                status="completed",
                duration_ms=300.0,
                answer="An answer.",
                generation=make_generation(),
                evidence=[make_evidence()],
                excluded_evidence=[
                    make_excluded_evidence(retrieval_position=0)
                ],
                context=make_context(),
            )

    def test_rejects_retrieval_position_outside_result_range(self) -> None:
        with pytest.raises(ValidationError, match="within the retrieved"):
            RAGQueryResponse(
                status="completed",
                duration_ms=300.0,
                answer="An answer.",
                generation=make_generation(),
                evidence=[make_evidence(retrieval_position=2)],
                excluded_evidence=[],
                context=ContextAccountingResponse(
                    token_count=120,
                    max_tokens=500,
                    counter_id="test-v1",
                    is_exact=False,
                    retrieved_count=1,
                    selected_count=1,
                    excluded_count=0,
                ),
            )

    def test_rejects_extra_response_fields(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            RAGQueryResponse(
                status="failed",
                duration_ms=100.0,
                failure=FailureResponse(stage="retrieval"),
                rendered_prompt="must not be exposed",
            )

    def test_response_models_reject_attribute_reassignment(self) -> None:
        result = make_completed_response()

        with pytest.raises(ValidationError):
            result.status = "failed"  # type: ignore[misc]
