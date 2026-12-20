
"""
Unit tests for retrieval evaluation domain models.

These tests verify input validation, immutable collection boundaries,
normalization, and stable case identity.
"""

import math

import pytest

from plugrag.domain.models import EvaluationCase, EvaluationDataset


class TestEvaluationCase:
    """Tests for individual retrieval evaluation cases."""

    def test_creates_valid_evaluation_case(self) -> None:
        case = EvaluationCase(
            case_id="case-001",
            query="  What is semantic retrieval?  ",
            relevant_chunk_ids=["chunk-001", "chunk-002"],
        )

        assert case.case_id == "case-001"
        assert case.query == "What is semantic retrieval?"
        assert case.relevant_chunk_ids == ("chunk-001", "chunk-002")
        assert case.filters is None
        assert case.min_score is None

    def test_normalizes_relevant_chunk_ids(self) -> None:
        case = EvaluationCase(
            case_id="case-001",
            query="Explain vector search",
            relevant_chunk_ids=[" chunk-001 ", "chunk-002"],
        )

        assert case.relevant_chunk_ids == ("chunk-001", "chunk-002")

    def test_normalizes_integer_min_score_to_float(self) -> None:
        case = EvaluationCase(
            case_id="case-001",
            query="Explain vector search",
            relevant_chunk_ids=["chunk-001"],
            min_score=1,
        )

        assert case.min_score == 1.0
        assert isinstance(case.min_score, float)

    def test_rejects_empty_case_id(self) -> None:
        with pytest.raises(ValueError, match="case ID cannot be empty"):
            EvaluationCase(
                case_id=" ",
                query="Explain vector search",
                relevant_chunk_ids=["chunk-001"],
            )

    def test_rejects_empty_query(self) -> None:
        with pytest.raises(ValueError, match="query cannot be empty"):
            EvaluationCase(
                case_id="case-001",
                query=" ",
                relevant_chunk_ids=["chunk-001"],
            )

    def test_rejects_empty_relevance_judgments(self) -> None:
        with pytest.raises(ValueError, match="at least one relevant"):
            EvaluationCase(
                case_id="case-001",
                query="Explain vector search",
                relevant_chunk_ids=[],
            )

    def test_rejects_invalid_relevant_chunk_collection(self) -> None:
        with pytest.raises(TypeError, match="list or tuple"):
            EvaluationCase(
                case_id="case-001",
                query="Explain vector search",
                relevant_chunk_ids={"chunk-001"},
            )

    def test_rejects_empty_relevant_chunk_id(self) -> None:
        with pytest.raises(ValueError, match="cannot be empty"):
            EvaluationCase(
                case_id="case-001",
                query="Explain vector search",
                relevant_chunk_ids=["chunk-001", " "],
            )

    def test_rejects_duplicate_relevant_chunk_ids(self) -> None:
        with pytest.raises(ValueError, match="Duplicate relevant chunk ID"):
            EvaluationCase(
                case_id="case-001",
                query="Explain vector search",
                relevant_chunk_ids=["chunk-001", "chunk-001"],
            )

    def test_rejects_boolean_min_score(self) -> None:
        with pytest.raises(TypeError, match="numeric value"):
            EvaluationCase(
                case_id="case-001",
                query="Explain vector search",
                relevant_chunk_ids=["chunk-001"],
                min_score=True,
            )

    @pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite_min_score(self, score: float) -> None:
        with pytest.raises(ValueError, match="must be finite"):
            EvaluationCase(
                case_id="case-001",
                query="Explain vector search",
                relevant_chunk_ids=["chunk-001"],
                min_score=score,
            )

    def test_rejects_invalid_filters(self) -> None:
        with pytest.raises(TypeError, match="VectorSearchFilter"):
            EvaluationCase(
                case_id="case-001",
                query="Explain vector search",
                relevant_chunk_ids=["chunk-001"],
                filters="invalid",
            )

    def test_case_is_immutable(self) -> None:
        case = EvaluationCase(
            case_id="case-001",
            query="Explain vector search",
            relevant_chunk_ids=["chunk-001"],
        )

        with pytest.raises(AttributeError):
            case.query = "Changed query"

    def test_input_list_mutation_does_not_change_case(self) -> None:
        relevant_ids = ["chunk-001"]

        case = EvaluationCase(
            case_id="case-001",
            query="Explain vector search",
            relevant_chunk_ids=relevant_ids,
        )

        relevant_ids.append("chunk-002")

        assert case.relevant_chunk_ids == ("chunk-001",)


class TestEvaluationDataset:
    """Tests for named retrieval evaluation datasets."""

    def create_case(self, case_id: str) -> EvaluationCase:
        """Create a valid case for dataset tests."""

        return EvaluationCase(
            case_id=case_id,
            query=f"Query for {case_id}",
            relevant_chunk_ids=["chunk-001"],
        )

    def test_creates_valid_dataset(self) -> None:
        cases = [
            self.create_case("case-001"),
            self.create_case("case-002"),
        ]

        dataset = EvaluationDataset(
            name="  Retrieval Benchmark  ",
            cases=cases,
            description="  Initial evaluation dataset  ",
        )

        assert dataset.name == "Retrieval Benchmark"
        assert dataset.case_count == 2
        assert len(dataset.cases) == 2
        assert dataset.description == "Initial evaluation dataset"

    def test_normalizes_cases_to_immutable_tuple(self) -> None:
        cases = [self.create_case("case-001")]

        dataset = EvaluationDataset(
            name="Retrieval Benchmark",
            cases=cases,
        )

        cases.append(self.create_case("case-002"))

        assert len(dataset.cases) == 1
        assert isinstance(dataset.cases, tuple)

    def test_rejects_empty_dataset_name(self) -> None:
        with pytest.raises(ValueError, match="name cannot be empty"):
            EvaluationDataset(
                name=" ",
                cases=[self.create_case("case-001")],
            )

    def test_rejects_empty_dataset(self) -> None:
        with pytest.raises(ValueError, match="at least one case"):
            EvaluationDataset(
                name="Retrieval Benchmark",
                cases=[],
            )

    def test_rejects_invalid_cases_collection(self) -> None:
        with pytest.raises(TypeError, match="list or tuple"):
            EvaluationDataset(
                name="Retrieval Benchmark",
                cases={},
            )

    def test_rejects_invalid_case(self) -> None:
        with pytest.raises(TypeError, match="EvaluationCase"):
            EvaluationDataset(
                name="Retrieval Benchmark",
                cases=["invalid"],
            )

    def test_rejects_duplicate_case_ids(self) -> None:
        with pytest.raises(ValueError, match="Duplicate evaluation case ID"):
            EvaluationDataset(
                name="Retrieval Benchmark",
                cases=[
                    self.create_case("case-001"),
                    self.create_case("case-001"),
                ],
            )

    def test_rejects_non_string_description(self) -> None:
        with pytest.raises(TypeError, match="description must be a string"):
            EvaluationDataset(
                name="Retrieval Benchmark",
                cases=[self.create_case("case-001")],
                description=123,
            )

    def test_dataset_is_immutable(self) -> None:
        dataset = EvaluationDataset(
            name="Retrieval Benchmark",
            cases=[self.create_case("case-001")],
        )

        with pytest.raises(AttributeError):
            dataset.name = "Changed name"
