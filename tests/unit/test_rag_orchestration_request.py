
"""Tests for the immutable RAGOrchestrationRequest application model."""

from dataclasses import FrozenInstanceError

import pytest

from plugrag.application.generation.rag_orchestration_request import (
    RAGOrchestrationRequest,
)
from plugrag.domain.models.vector_search_filter import VectorSearchFilter


class TestRAGOrchestrationRequest:
    """Validate request construction, input constraints, and immutability."""

    def test_accepts_minimal_request(self) -> None:
        request = RAGOrchestrationRequest(query="Explain retrieval-augmented generation.")

        assert request.query == "Explain retrieval-augmented generation."
        assert request.retrieval_limit == 5
        assert request.search_filter is None
        assert request.min_score is None
        assert dict(request.prompt_variables) == {}
        assert request.temperature is None
        assert request.max_output_tokens is None
        assert request.timeout_seconds is None

    def test_accepts_all_supported_options(self) -> None:
        search_filter = VectorSearchFilter(
            source="handbook.pdf",
            metadata={"category": "engineering"},
        )
        variables = {
            "audience": "software engineers",
            "style": "technical",
        }

        request = RAGOrchestrationRequest(
            query="Explain the architecture.",
            retrieval_limit=10,
            search_filter=search_filter,
            min_score=0.65,
            prompt_variables=variables,
            temperature=0.7,
            max_output_tokens=512,
            timeout_seconds=30,
        )

        assert request.query == "Explain the architecture."
        assert request.retrieval_limit == 10
        assert request.search_filter is search_filter
        assert request.min_score == 0.65
        assert dict(request.prompt_variables) == variables
        assert request.temperature == 0.7
        assert request.max_output_tokens == 512
        assert request.timeout_seconds == 30.0

    @pytest.mark.parametrize("query", ["", " ", "\t\n"])
    def test_rejects_empty_query(self, query: str) -> None:
        with pytest.raises(ValueError, match="query"):
            RAGOrchestrationRequest(query=query)

    @pytest.mark.parametrize("query", [None, 123, True])
    def test_rejects_invalid_query_types(self, query: object) -> None:
        with pytest.raises(ValueError, match="query"):
            RAGOrchestrationRequest(query=query)  # type: ignore[arg-type]

    @pytest.mark.parametrize("limit", [1, 5, 20])
    def test_accepts_positive_retrieval_limit(self, limit: int) -> None:
        request = RAGOrchestrationRequest(
            query="Valid query.",
            retrieval_limit=limit,
        )

        assert request.retrieval_limit == limit

    @pytest.mark.parametrize("limit", [0, -1])
    def test_rejects_non_positive_retrieval_limit(self, limit: int) -> None:
        with pytest.raises(ValueError, match="greater than zero"):
            RAGOrchestrationRequest(
                query="Valid query.",
                retrieval_limit=limit,
            )

    @pytest.mark.parametrize("limit", [True, False, 1.5, "5"])
    def test_rejects_invalid_retrieval_limit_types(self, limit: object) -> None:
        with pytest.raises(TypeError, match="retrieval_limit"):
            RAGOrchestrationRequest(
                query="Valid query.",
                retrieval_limit=limit,  # type: ignore[arg-type]
            )

    def test_accepts_vector_search_filter(self) -> None:
        search_filter = VectorSearchFilter(
            source="manual.pdf",
            document_id="document-001",
        )

        request = RAGOrchestrationRequest(
            query="Find relevant material.",
            search_filter=search_filter,
        )

        assert request.search_filter is search_filter

    @pytest.mark.parametrize("search_filter", [{}, "source.pdf", 123])
    def test_rejects_invalid_search_filter_types(
        self,
        search_filter: object,
    ) -> None:
        with pytest.raises(TypeError, match="search_filter"):
            RAGOrchestrationRequest(
                query="Valid query.",
                search_filter=search_filter,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("score", [0.0, 0.5, 0.85, 1, -0.5])
    def test_accepts_finite_minimum_score(self, score: float) -> None:
        request = RAGOrchestrationRequest(
            query="Valid query.",
            min_score=score,
        )

        assert request.min_score == float(score)

    @pytest.mark.parametrize(
        "score",
        [float("nan"), float("inf"), -float("inf")],
    )
    def test_rejects_non_finite_minimum_score(self, score: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            RAGOrchestrationRequest(
                query="Valid query.",
                min_score=score,
            )

    @pytest.mark.parametrize("score", [True, False, "0.5", None])
    def test_rejects_invalid_minimum_score_types(
        self,
        score: object,
    ) -> None:
        if score is None:
            return

        with pytest.raises(TypeError, match="min_score"):
            RAGOrchestrationRequest(
                query="Valid query.",
                min_score=score,  # type: ignore[arg-type]
            )

    def test_accepts_additional_prompt_variables(self) -> None:
        variables = {
            "audience": "developers",
            "response_style": "concise",
            "language": "English",
        }

        request = RAGOrchestrationRequest(
            query="Explain the system.",
            prompt_variables=variables,
        )

        assert dict(request.prompt_variables) == variables

    @pytest.mark.parametrize(
        "variables",
        [None, [], "invalid"],
    )
    def test_rejects_non_mapping_prompt_variables(
        self,
        variables: object,
    ) -> None:
        with pytest.raises(TypeError, match="prompt_variables"):
            RAGOrchestrationRequest(
                query="Valid query.",
                prompt_variables=variables,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("name", ["", " ", "\t"])
    def test_rejects_empty_prompt_variable_names(self, name: str) -> None:
        with pytest.raises(ValueError, match="non-empty strings"):
            RAGOrchestrationRequest(
                query="Valid query.",
                prompt_variables={name: "value"},
            )

    @pytest.mark.parametrize(
        "name",
        [
            "1audience",
            "response-style",
            "response style",
            "audience.name",
            "context ",
            "user@name",
        ],
    )
    def test_rejects_invalid_prompt_variable_names(self, name: str) -> None:
        with pytest.raises(ValueError, match="Invalid prompt variable name"):
            RAGOrchestrationRequest(
                query="Valid query.",
                prompt_variables={name: "value"},
            )

    @pytest.mark.parametrize("name", ["query", "context"])
    def test_rejects_reserved_prompt_variable_names(self, name: str) -> None:
        with pytest.raises(ValueError, match="reserved"):
            RAGOrchestrationRequest(
                query="Valid query.",
                prompt_variables={name: "attempted override"},
            )

    @pytest.mark.parametrize(
        "value",
        [None, 123, True, 1.5, ["value"], {"nested": "value"}],
    )
    def test_rejects_non_string_prompt_variable_values(
        self,
        value: object,
    ) -> None:
        with pytest.raises(TypeError, match="must have a string value"):
            RAGOrchestrationRequest(
                query="Valid query.",
                prompt_variables={"audience": value},  # type: ignore[dict-item]
            )

    def test_prompt_variables_are_defensively_copied(self) -> None:
        original = {"audience": "developers"}

        request = RAGOrchestrationRequest(
            query="Valid query.",
            prompt_variables=original,
        )

        original["audience"] = "administrators"
        original["new_variable"] = "new value"

        assert dict(request.prompt_variables) == {
            "audience": "developers",
        }

    def test_prompt_variables_are_immutable(self) -> None:
        request = RAGOrchestrationRequest(
            query="Valid query.",
            prompt_variables={"audience": "developers"},
        )

        with pytest.raises(TypeError):
            request.prompt_variables["audience"] = "administrators"  # type: ignore[index]

    @pytest.mark.parametrize("temperature", [0.0, 0.5, 1, 2.0])
    def test_accepts_temperature_within_supported_range(
        self,
        temperature: float,
    ) -> None:
        request = RAGOrchestrationRequest(
            query="Valid query.",
            temperature=temperature,
        )

        assert request.temperature == float(temperature)

    @pytest.mark.parametrize("temperature", [-0.01, 2.01])
    def test_rejects_temperature_outside_supported_range(
        self,
        temperature: float,
    ) -> None:
        with pytest.raises(ValueError, match="temperature"):
            RAGOrchestrationRequest(
                query="Valid query.",
                temperature=temperature,
            )

    @pytest.mark.parametrize(
        "temperature",
        [float("nan"), float("inf"), -float("inf")],
    )
    def test_rejects_non_finite_temperature(
        self,
        temperature: float,
    ) -> None:
        with pytest.raises(ValueError, match="finite"):
            RAGOrchestrationRequest(
                query="Valid query.",
                temperature=temperature,
            )

    @pytest.mark.parametrize("temperature", [True, False, "0.7"])
    def test_rejects_invalid_temperature_types(
        self,
        temperature: object,
    ) -> None:
        with pytest.raises(TypeError, match="temperature"):
            RAGOrchestrationRequest(
                query="Valid query.",
                temperature=temperature,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("token_limit", [1, 128, 4096])
    def test_accepts_positive_output_token_limit(
        self,
        token_limit: int,
    ) -> None:
        request = RAGOrchestrationRequest(
            query="Valid query.",
            max_output_tokens=token_limit,
        )

        assert request.max_output_tokens == token_limit

    @pytest.mark.parametrize("token_limit", [0, -1])
    def test_rejects_non_positive_output_token_limit(
        self,
        token_limit: int,
    ) -> None:
        with pytest.raises(ValueError, match="greater than zero"):
            RAGOrchestrationRequest(
                query="Valid query.",
                max_output_tokens=token_limit,
            )

    @pytest.mark.parametrize("token_limit", [True, False, 1.5, "100"])
    def test_rejects_invalid_output_token_limit_types(
        self,
        token_limit: object,
    ) -> None:
        with pytest.raises(TypeError, match="max_output_tokens"):
            RAGOrchestrationRequest(
                query="Valid query.",
                max_output_tokens=token_limit,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("timeout", [0.001, 1, 30.5])
    def test_accepts_positive_timeout(self, timeout: float) -> None:
        request = RAGOrchestrationRequest(
            query="Valid query.",
            timeout_seconds=timeout,
        )

        assert request.timeout_seconds == float(timeout)

    @pytest.mark.parametrize("timeout", [0, -1, -0.1])
    def test_rejects_non_positive_timeout(self, timeout: float) -> None:
        with pytest.raises(ValueError, match="greater than zero"):
            RAGOrchestrationRequest(
                query="Valid query.",
                timeout_seconds=timeout,
            )

    @pytest.mark.parametrize(
        "timeout",
        [float("nan"), float("inf"), -float("inf")],
    )
    def test_rejects_non_finite_timeout(self, timeout: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            RAGOrchestrationRequest(
                query="Valid query.",
                timeout_seconds=timeout,
            )

    @pytest.mark.parametrize("timeout", [True, False, "30"])
    def test_rejects_invalid_timeout_types(self, timeout: object) -> None:
        with pytest.raises(TypeError, match="timeout_seconds"):
            RAGOrchestrationRequest(
                query="Valid query.",
                timeout_seconds=timeout,  # type: ignore[arg-type]
            )

    def test_request_is_immutable(self) -> None:
        request = RAGOrchestrationRequest(query="Valid query.")

        with pytest.raises(FrozenInstanceError):
            request.query = "Changed query."  # type: ignore[misc]
