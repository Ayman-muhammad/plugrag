"""Tests for the public PlugRAG HTTP request schemas."""

import pytest
from pydantic import ValidationError

from plugrag.api.schemas import RAGQueryFilters, RAGQueryRequest


class TestRAGQueryFilters:
    """Validate retrieval filter request contracts."""

    def test_accepts_source_filter(self) -> None:
        filters = RAGQueryFilters(source="manual.pdf")

        assert filters.source == "manual.pdf"
        assert filters.document_id is None
        assert filters.metadata == {}

    def test_accepts_document_and_metadata_filters(self) -> None:
        filters = RAGQueryFilters(
            document_id="document-123",
            metadata={
                "category": "finance",
                "verified": True,
                "revision": 3,
                "confidence": 0.95,
            },
        )

        assert filters.document_id == "document-123"
        assert filters.metadata["category"] == "finance"
        assert filters.metadata["verified"] is True
        assert filters.metadata["revision"] == 3
        assert filters.metadata["confidence"] == 0.95

    @pytest.mark.parametrize("field", ["source", "document_id"])
    @pytest.mark.parametrize("value", ["", " ", "\t\n"])
    def test_rejects_blank_identifiers(self, field: str, value: str) -> None:
        with pytest.raises(ValidationError):
            RAGQueryFilters(**{field: value})

    @pytest.mark.parametrize("key", ["", " ", "category.subcategory"])
    def test_rejects_invalid_metadata_keys(self, key: str) -> None:
        with pytest.raises(ValidationError):
            RAGQueryFilters(metadata={key: "finance"})

    def test_rejects_nested_metadata_values(self) -> None:
        with pytest.raises(ValidationError):
            RAGQueryFilters(
                metadata={"category": {"name": "finance"}}
            )

    def test_rejects_unknown_filter_fields(self) -> None:
        with pytest.raises(ValidationError):
            RAGQueryFilters(unrecognized="value")

    def test_filter_schema_is_immutable(self) -> None:
        filters = RAGQueryFilters(source="manual.pdf")

        with pytest.raises(ValidationError):
            filters.source = "other.pdf"  # type: ignore[misc]


class TestRAGQueryRequest:
    """Validate the public RAG query request contract."""

    def test_accepts_minimal_request(self) -> None:
        request = RAGQueryRequest(
            query="Explain retrieval-augmented generation."
        )

        assert request.query == "Explain retrieval-augmented generation."
        assert request.retrieval_limit is None
        assert request.filters is None
        assert request.min_score is None
        assert request.prompt_variables == {}
        assert request.temperature is None
        assert request.max_output_tokens is None
        assert request.timeout_seconds is None

    def test_accepts_omitted_retrieval_limit(self) -> None:
        """An omitted limit is resolved using deployment configuration."""

        request = RAGQueryRequest(query="Explain RAG.")

        assert request.retrieval_limit is None

    def test_accepts_explicit_retrieval_limit(self) -> None:
        """An explicit client limit overrides the deployment default."""

        request = RAGQueryRequest(
            query="Explain RAG.",
            retrieval_limit=12,
        )

        assert request.retrieval_limit == 12

    def test_accepts_null_retrieval_limit(self) -> None:
        """Explicit null has the same meaning as an omitted limit."""

        request = RAGQueryRequest(
            query="Explain RAG.",
            retrieval_limit=None,
        )

        assert request.retrieval_limit is None

    def test_accepts_all_supported_options(self) -> None:
        request = RAGQueryRequest(
            query="Explain RAG.",
            retrieval_limit=10,
            filters=RAGQueryFilters(
                source="guide.pdf",
                metadata={"department": "engineering"},
            ),
            min_score=0.65,
            prompt_variables={"tone": "technical"},
            temperature=0.7,
            max_output_tokens=512,
            timeout_seconds=30.0,
        )

        assert request.retrieval_limit == 10
        assert request.filters is not None
        assert request.filters.source == "guide.pdf"
        assert request.min_score == 0.65
        assert request.prompt_variables == {"tone": "technical"}
        assert request.temperature == 0.7
        assert request.max_output_tokens == 512
        assert request.timeout_seconds == 30.0

    def test_accepts_integer_min_score(self) -> None:
        """Integer thresholds remain valid numeric inputs."""

        request = RAGQueryRequest(
            query="Explain RAG.",
            min_score=1,
        )

        assert request.min_score == 1

    @pytest.mark.parametrize("score", [True, False])
    def test_rejects_boolean_min_score(self, score: bool) -> None:
        """Booleans must not be coerced into numeric similarity scores."""

        with pytest.raises(ValidationError):
            RAGQueryRequest(
                query="Valid query.",
                min_score=score,
            )

    @pytest.mark.parametrize("score", ["0.65", "1", "invalid"])
    def test_rejects_string_min_score(self, score: str) -> None:
        """The HTTP boundary must not perform implicit numeric coercion."""

        with pytest.raises(ValidationError):
            RAGQueryRequest(
                query="Valid query.",
                min_score=score,
            )

    @pytest.mark.parametrize("query", ["", " ", "\t\n"])
    def test_rejects_empty_query(self, query: str) -> None:
        with pytest.raises(ValidationError):
            RAGQueryRequest(query=query)

    @pytest.mark.parametrize("limit", [0, -1])
    def test_rejects_non_positive_retrieval_limit(self, limit: int) -> None:
        with pytest.raises(ValidationError):
            RAGQueryRequest(query="Valid query.", retrieval_limit=limit)

    @pytest.mark.parametrize("limit", [True, 1.5, "5"])
    def test_rejects_invalid_retrieval_limit_types(self, limit: object) -> None:
        with pytest.raises(ValidationError):
            RAGQueryRequest(
                query="Valid query.",
                retrieval_limit=limit,
            )

    def test_rejects_empty_filter_object(self) -> None:
        with pytest.raises(ValidationError, match="at least one"):
            RAGQueryRequest(
                query="Valid query.",
                filters=RAGQueryFilters(),
            )

    def test_accepts_filter_with_metadata_only(self) -> None:
        request = RAGQueryRequest(
            query="Valid query.",
            filters=RAGQueryFilters(metadata={"category": "finance"}),
        )

        assert request.filters is not None
        assert request.filters.metadata["category"] == "finance"

    @pytest.mark.parametrize(
        "score",
        [float("nan"), float("inf"), -float("inf")],
    )
    def test_rejects_non_finite_min_score(self, score: float) -> None:
        with pytest.raises(ValidationError):
            RAGQueryRequest(query="Valid query.", min_score=score)

    @pytest.mark.parametrize("temperature", [-0.01, 2.01])
    def test_rejects_temperature_outside_supported_range(
        self,
        temperature: float,
    ) -> None:
        with pytest.raises(ValidationError):
            RAGQueryRequest(
                query="Valid query.",
                temperature=temperature,
            )

    @pytest.mark.parametrize(
        "value",
        [float("nan"), float("inf"), -float("inf")],
    )
    def test_rejects_non_finite_generation_options(self, value: float) -> None:
        for field in ("temperature", "timeout_seconds"):
            with pytest.raises(ValidationError):
                RAGQueryRequest(
                    query="Valid query.",
                    **{field: value},
                )

    @pytest.mark.parametrize("token_limit", [0, -1])
    def test_rejects_non_positive_output_token_limit(
        self,
        token_limit: int,
    ) -> None:
        with pytest.raises(ValidationError):
            RAGQueryRequest(
                query="Valid query.",
                max_output_tokens=token_limit,
            )

    @pytest.mark.parametrize("timeout", [0.0, -1.0])
    def test_rejects_non_positive_timeout(self, timeout: float) -> None:
        with pytest.raises(ValidationError):
            RAGQueryRequest(
                query="Valid query.",
                timeout_seconds=timeout,
            )

    @pytest.mark.parametrize(
        "variables",
        [
            {"": "value"},
            {" ": "value"},
            {"1tone": "value"},
            {"tone-style": "value"},
            {"tone.style": "value"},
            {"tone style": "value"},
        ],
    )
    def test_rejects_invalid_prompt_variable_names(
        self,
        variables: dict[str, str],
    ) -> None:
        with pytest.raises(ValidationError):
            RAGQueryRequest(
                query="Valid query.",
                prompt_variables=variables,
            )

    @pytest.mark.parametrize("reserved", ["query", "context"])
    def test_rejects_reserved_prompt_variables(self, reserved: str) -> None:
        with pytest.raises(ValidationError, match="reserved"):
            RAGQueryRequest(
                query="Valid query.",
                prompt_variables={reserved: "override"},
            )

    def test_accepts_valid_prompt_variable_names(self) -> None:
        request = RAGQueryRequest(
            query="Valid query.",
            prompt_variables={
                "tone": "technical",
                "response_style": "concise",
                "_internal_style": "neutral",
            },
        )

        assert len(request.prompt_variables) == 3

    def test_rejects_unknown_request_fields(self) -> None:
        with pytest.raises(ValidationError):
            RAGQueryRequest(
                query="Valid query.",
                model_name="client-selected-model",
            )

    def test_request_schema_is_immutable(self) -> None:
        request = RAGQueryRequest(query="Valid query.")

        with pytest.raises(ValidationError):
            request.query = "Changed query."  # type: ignore[misc]
