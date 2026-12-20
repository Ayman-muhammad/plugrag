
"""Tests for the retrieval evaluation application service."""

from types import SimpleNamespace

import pytest

from plugrag.application.evaluation import (
    EvaluationCaseStatus,
    EvaluationService,
)
from plugrag.application.retrieval.vector_store_service import VectorStoreService
from plugrag.domain.models.evaluation_case import EvaluationCase
from plugrag.domain.models.evaluation_dataset import EvaluationDataset
from plugrag.domain.models.vector_search_filter import VectorSearchFilter


class FakeEmbedder:
    """Return a deterministic query vector for service tests."""

    def embed(self, texts):
        return [[0.1, 0.2] for _ in texts]

class FakeVectorStore:
    """Return configured results and record retrieval arguments."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def search(self, query_vector, limit, filters=None, min_score=None):
        self.calls.append({
            "query_vector": query_vector,
            "limit": limit,
            "filters": filters,
            "min_score": min_score,
        })

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        return response

def make_result(*chunk_ids):
    """Create lightweight retrieval results with chunk IDs."""
    return [
        SimpleNamespace(chunk_id=chunk_id)
        for chunk_id in chunk_ids
    ]

def make_retrieval_service(responses):
    """Build the real application retrieval service with fake adapters."""
    vector_store = FakeVectorStore(responses)

    retrieval_service = VectorStoreService(
        vector_store=vector_store,
        embedder=FakeEmbedder(),
        model_name="test-embedding-model",
    )

    return retrieval_service, vector_store

def make_dataset(cases):
    """Build a validated dataset from evaluation cases."""
    return EvaluationDataset(
        name="Unit test benchmark",
        description="Controlled retrieval evaluation cases.",
        cases=cases,
    )

def make_case(
    case_id,
    query=None,
    relevant_ids=("chunk-a",),
    filters=None,
    min_score=None,
):
    """Create a concise evaluation case for tests."""
    return EvaluationCase(
        case_id=case_id,
        query=query or f"Query for {case_id}",
        relevant_chunk_ids=relevant_ids,
        filters=filters,
        min_score=min_score,
    )

class TestEvaluationServiceConfiguration:
    def test_uses_default_cutoffs(self):
        retrieval_service, _ = make_retrieval_service([])

        service = EvaluationService(retrieval_service)

        assert service.cutoffs == (1, 3, 5)

    def test_normalizes_cutoff_order(self):
        retrieval_service, _ = make_retrieval_service([])

        service = EvaluationService(
            retrieval_service,
            cutoffs=(5, 1, 3),
        )

        assert service.cutoffs == (1, 3, 5)

    def test_rejects_empty_cutoffs(self):
        retrieval_service, _ = make_retrieval_service([])

        with pytest.raises(ValueError):
            EvaluationService(retrieval_service, cutoffs=())

    def test_rejects_non_integer_cutoff(self):
        retrieval_service, _ = make_retrieval_service([])

        with pytest.raises(TypeError):
            EvaluationService(retrieval_service, cutoffs=(1, 2.5))

    def test_rejects_boolean_cutoff(self):
        retrieval_service, _ = make_retrieval_service([])

        with pytest.raises(TypeError):
            EvaluationService(retrieval_service, cutoffs=(True,))

    def test_rejects_non_positive_cutoff(self):
        retrieval_service, _ = make_retrieval_service([])

        with pytest.raises(ValueError):
            EvaluationService(retrieval_service, cutoffs=(0,))

    def test_rejects_duplicate_cutoffs(self):
        retrieval_service, _ = make_retrieval_service([])

        with pytest.raises(ValueError):
            EvaluationService(retrieval_service, cutoffs=(1, 1))

class TestEvaluationServiceExecution:
    def test_evaluates_a_dataset(self):
        retrieval_service, vector_store = make_retrieval_service([
            make_result("chunk-a", "chunk-b"),
            make_result("chunk-x", "chunk-b"),
        ])

        service = EvaluationService(retrieval_service, cutoffs=(1, 2))

        dataset = make_dataset([
            make_case("case-1", relevant_ids=("chunk-a",)),
            make_case("case-2", relevant_ids=("chunk-b",)),
        ])

        report = service.evaluate(dataset)

        assert report.dataset_name == "Unit test benchmark"
        assert report.total_cases == 2
        assert report.successful_cases == 2
        assert report.failed_cases == 0
        assert report.is_successful is True
        assert report.success_rate == 1.0

        assert report.case_results[0].status is EvaluationCaseStatus.SUCCESS
        assert report.case_results[0].retrieved_chunk_ids == (
            "chunk-a",
            "chunk-b",
        )

        assert report.case_results[0].metrics[1].precision == 1.0
        assert report.case_results[0].metrics[1].recall == 1.0
        assert report.case_results[0].metrics[1].reciprocal_rank == 1.0

        assert report.case_results[1].metrics[1].precision == 0.0
        assert report.case_results[1].metrics[2].recall == 1.0
        assert report.case_results[1].metrics[2].reciprocal_rank == 0.5

        assert report.aggregate_metrics[1].precision == 0.5
        assert report.aggregate_metrics[1].recall == 0.5
        assert report.aggregate_metrics[1].reciprocal_rank == 0.5

        assert len(vector_store.calls) == 2
        assert all(call["limit"] == 2 for call in vector_store.calls)

    def test_passes_case_filters_and_min_score_to_retrieval(self):
        filters = VectorSearchFilter(source="handbook.pdf")

        retrieval_service, vector_store = make_retrieval_service([
            make_result("chunk-a"),
        ])

        service = EvaluationService(retrieval_service, cutoffs=(3,))

        dataset = make_dataset([
            make_case(
                "filtered-case",
                filters=filters,
                min_score=0.65,
            ),
        ])

        service.evaluate(dataset)

        assert vector_store.calls[0]["filters"] == filters
        assert vector_store.calls[0]["min_score"] == 0.65
        assert vector_store.calls[0]["limit"] == 3

    def test_uses_largest_cutoff_as_retrieval_limit(self):
        retrieval_service, vector_store = make_retrieval_service([
            make_result("chunk-a"),
        ])

        service = EvaluationService(retrieval_service, cutoffs=(2, 7, 4))

        service.evaluate(make_dataset([make_case("case-1")]))

        assert vector_store.calls[0]["limit"] == 7

    def test_records_latency_for_successful_cases(self):
        retrieval_service, _ = make_retrieval_service([
            make_result("chunk-a"),
        ])

        service = EvaluationService(retrieval_service, cutoffs=(1,))

        report = service.evaluate(
            make_dataset([make_case("case-1")])
        )

        assert report.case_results[0].latency_ms >= 0
        assert report.average_latency_ms >= 0

    def test_isolates_a_failed_case(self):
        retrieval_service, _ = make_retrieval_service([
            RuntimeError("Simulated retrieval failure"),
            make_result("chunk-a"),
        ])

        service = EvaluationService(retrieval_service, cutoffs=(1,))

        report = service.evaluate(make_dataset([
            make_case("failed-case"),
            make_case("successful-case"),
        ]))

        assert report.total_cases == 2
        assert report.successful_cases == 1
        assert report.failed_cases == 1
        assert report.is_successful is False

        failed = report.case_results[0]
        successful = report.case_results[1]

        assert failed.status is EvaluationCaseStatus.FAILED
        assert failed.error_type == "RuntimeError"
        assert failed.error_message == "Simulated retrieval failure"
        assert failed.metrics == {}

        assert successful.status is EvaluationCaseStatus.SUCCESS
        assert successful.metrics[1].precision == 1.0

        # Aggregate metrics include only the successful case.
        assert report.aggregate_metrics[1].precision == 1.0

    def test_all_failed_cases_produce_no_quality_aggregates(self):
        retrieval_service, _ = make_retrieval_service([
            RuntimeError("First failure"),
            RuntimeError("Second failure"),
        ])

        service = EvaluationService(retrieval_service, cutoffs=(1, 3))

        report = service.evaluate(make_dataset([
            make_case("case-1"),
            make_case("case-2"),
        ]))

        assert report.successful_cases == 0
        assert report.failed_cases == 2
        assert report.success_rate == 0.0
        assert report.aggregate_metrics == {}

    def test_empty_retrieval_is_a_successful_zero_score(self):
        retrieval_service, _ = make_retrieval_service([[]])

        service = EvaluationService(retrieval_service, cutoffs=(1,))

        report = service.evaluate(
            make_dataset([make_case("empty-results")])
        )

        result = report.case_results[0]

        assert result.status is EvaluationCaseStatus.SUCCESS
        assert result.retrieved_chunk_ids == ()
        assert result.metrics[1].precision == 0.0
        assert result.metrics[1].recall == 0.0
        assert result.metrics[1].reciprocal_rank == 0.0

    def test_invalid_retrieval_result_is_recorded_as_failure(self):
        retrieval_service, _ = make_retrieval_service([
            [SimpleNamespace(chunk_id="")],
        ])

        service = EvaluationService(retrieval_service, cutoffs=(1,))

        report = service.evaluate(
            make_dataset([make_case("invalid-result")])
        )

        result = report.case_results[0]

        assert result.status is EvaluationCaseStatus.FAILED
        assert result.error_type == "ValueError"
        assert result.metrics == {}

    def test_rejects_invalid_dataset_argument(self):
        retrieval_service, _ = make_retrieval_service([])

        service = EvaluationService(retrieval_service)

        with pytest.raises(TypeError):
            service.evaluate("not a dataset")