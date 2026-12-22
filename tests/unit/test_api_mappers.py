"""Tests for mapping public API requests into application contracts."""

from types import MappingProxyType

import pytest

from plugrag.api.mappers import to_rag_orchestration_request
from plugrag.api.schemas import RAGQueryFilters, RAGQueryRequest
from plugrag.application.generation.rag_orchestration_request import (
    RAGOrchestrationRequest,
)
from plugrag.domain.models.vector_search_filter import VectorSearchFilter


class TestToRAGOrchestrationRequest:
    """Verify HTTP-to-application request translation."""

    def test_maps_minimal_request_using_configured_default(self) -> None:
        api_request = RAGQueryRequest(
            query="Explain retrieval-augmented generation."
        )

        result = to_rag_orchestration_request(
            api_request,
            default_retrieval_limit=7,
        )

        assert isinstance(result, RAGOrchestrationRequest)
        assert result.query == api_request.query
        assert result.retrieval_limit == 7
        assert result.search_filter is None
        assert result.min_score is None
        assert result.prompt_variables == {}
        assert result.temperature is None
        assert result.max_output_tokens is None
        assert result.timeout_seconds is None

    def test_explicit_request_limit_overrides_configured_default(self) -> None:
        api_request = RAGQueryRequest(
            query="Explain RAG.",
            retrieval_limit=12,
        )

        result = to_rag_orchestration_request(
            api_request,
            default_retrieval_limit=7,
        )

        assert result.retrieval_limit == 12

    def test_null_request_limit_uses_configured_default(self) -> None:
        api_request = RAGQueryRequest(
            query="Explain RAG.",
            retrieval_limit=None,
        )

        result = to_rag_orchestration_request(
            api_request,
            default_retrieval_limit=9,
        )

        assert result.retrieval_limit == 9

    def test_maps_all_supported_request_options(self) -> None:
        api_request = RAGQueryRequest(
            query="Explain RAG.",
            retrieval_limit=12,
            filters=RAGQueryFilters(
                source="guide.pdf",
                document_id="document-123",
                metadata={
                    "department": "engineering",
                    "verified": True,
                    "revision": 4,
                    "confidence": 0.95,
                },
            ),
            min_score=0.65,
            prompt_variables={
                "tone": "technical",
                "response_style": "concise",
            },
            temperature=0.7,
            max_output_tokens=512,
            timeout_seconds=30.0,
        )

        result = to_rag_orchestration_request(
            api_request,
            default_retrieval_limit=5,
        )

        assert result.query == "Explain RAG."
        assert result.retrieval_limit == 12
        assert result.min_score == 0.65
        assert result.temperature == 0.7
        assert result.max_output_tokens == 512
        assert result.timeout_seconds == 30.0
        assert dict(result.prompt_variables) == {
            "tone": "technical",
            "response_style": "concise",
        }

        assert isinstance(result.search_filter, VectorSearchFilter)
        assert result.search_filter.source == "guide.pdf"
        assert result.search_filter.document_id == "document-123"
        assert dict(result.search_filter.metadata) == {
            "department": "engineering",
            "verified": True,
            "revision": 4,
            "confidence": 0.95,
        }

    def test_normalizes_integer_min_score_through_application_contract(
        self,
    ) -> None:
        """Ensure integer API thresholds become floats in the application."""

        api_request = RAGQueryRequest(
            query="Explain RAG.",
            min_score=1,
        )

        result = to_rag_orchestration_request(
            api_request,
            default_retrieval_limit=5,
        )

        assert result.min_score == 1.0
        assert isinstance(result.min_score, float)

    def test_rejects_zero_configured_default(self) -> None:
        api_request = RAGQueryRequest(query="Explain RAG.")

        with pytest.raises(
            ValueError,
            match="default_retrieval_limit must be greater than zero",
        ):
            to_rag_orchestration_request(
                api_request,
                default_retrieval_limit=0,
            )

    def test_rejects_negative_configured_default(self) -> None:
        api_request = RAGQueryRequest(query="Explain RAG.")

        with pytest.raises(
            ValueError,
            match="default_retrieval_limit must be greater than zero",
        ):
            to_rag_orchestration_request(
                api_request,
                default_retrieval_limit=-1,
            )

    @pytest.mark.parametrize(
        "invalid_default",
        [
            True,
            False,
            1.5,
            "5",
            None,
        ],
    )
    def test_rejects_non_integer_configured_default(
        self,
        invalid_default: object,
    ) -> None:
        api_request = RAGQueryRequest(query="Explain RAG.")

        with pytest.raises(
            TypeError,
            match="default_retrieval_limit must be an integer",
        ):
            to_rag_orchestration_request(
                api_request,
                default_retrieval_limit=invalid_default,  # type: ignore[arg-type]
            )

    def test_maps_metadata_only_filter(self) -> None:
        api_request = RAGQueryRequest(
            query="Find finance documents.",
            filters=RAGQueryFilters(
                metadata={"category": "finance"},
            ),
        )

        result = to_rag_orchestration_request(
            api_request,
            default_retrieval_limit=5,
        )

        assert result.search_filter is not None
        assert result.search_filter.source is None
        assert result.search_filter.document_id is None
        assert dict(result.search_filter.metadata) == {
            "category": "finance",
        }

    def test_maps_source_only_filter(self) -> None:
        api_request = RAGQueryRequest(
            query="Search this source.",
            filters=RAGQueryFilters(source="manual.pdf"),
        )

        result = to_rag_orchestration_request(
            api_request,
            default_retrieval_limit=5,
        )

        assert result.search_filter == VectorSearchFilter(
            source="manual.pdf",
        )

    def test_maps_document_id_only_filter(self) -> None:
        api_request = RAGQueryRequest(
            query="Search this document.",
            filters=RAGQueryFilters(document_id="document-456"),
        )

        result = to_rag_orchestration_request(
            api_request,
            default_retrieval_limit=5,
        )

        assert result.search_filter == VectorSearchFilter(
            document_id="document-456",
        )

    def test_application_request_owns_immutable_prompt_variables(self) -> None:
        api_request = RAGQueryRequest(
            query="Explain RAG.",
            prompt_variables={"tone": "technical"},
        )

        result = to_rag_orchestration_request(
            api_request,
            default_retrieval_limit=5,
        )

        assert isinstance(result.prompt_variables, MappingProxyType)
        assert result.prompt_variables["tone"] == "technical"

        with pytest.raises(TypeError):
            result.prompt_variables["tone"] = "casual"  # type: ignore[index]

    def test_filter_metadata_is_defensively_frozen(self) -> None:
        api_request = RAGQueryRequest(
            query="Find finance documents.",
            filters=RAGQueryFilters(
                metadata={"category": "finance"},
            ),
        )

        result = to_rag_orchestration_request(
            api_request,
            default_retrieval_limit=5,
        )

        assert result.search_filter is not None
        assert isinstance(
            result.search_filter.metadata,
            MappingProxyType,
        )

        with pytest.raises(TypeError):
            result.search_filter.metadata["category"] = "engineering"  # type: ignore[index]

    def test_does_not_modify_api_request(self) -> None:
        api_request = RAGQueryRequest(
            query="Explain RAG.",
            filters=RAGQueryFilters(
                source="guide.pdf",
                metadata={"category": "technical"},
            ),
            prompt_variables={"tone": "technical"},
        )

        original_query = api_request.query
        original_source = api_request.filters.source
        original_metadata = dict(api_request.filters.metadata)
        original_variables = dict(api_request.prompt_variables)

        to_rag_orchestration_request(
            api_request,
            default_retrieval_limit=5,
        )

        assert api_request.query == original_query
        assert api_request.filters.source == original_source
        assert dict(api_request.filters.metadata) == original_metadata
        assert dict(api_request.prompt_variables) == original_variables

    def test_application_request_is_independent_of_api_schema_type(self) -> None:
        api_request = RAGQueryRequest(
            query="Explain RAG.",
        )

        result = to_rag_orchestration_request(
            api_request,
            default_retrieval_limit=5,
        )

        assert type(result) is RAGOrchestrationRequest
        assert not isinstance(result, RAGQueryRequest)
