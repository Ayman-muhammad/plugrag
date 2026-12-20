
"""Tests for immutable retrieval evaluation result models."""

import pytest

from plugrag.application.evaluation.evaluation_result import (
    EvaluationCaseResult,
    EvaluationCaseStatus,
    EvaluationDatasetResult,
    RetrievalMetrics,
)


def make_metrics(
    precision: float = 1.0,
    recall: float = 1.0,
    reciprocal_rank: float = 1.0,
) -> RetrievalMetrics:
    """Create deterministic retrieval metrics."""
    return RetrievalMetrics(
        precision=precision,
        recall=recall,
        reciprocal_rank=reciprocal_rank,
    )


def make_successful_result(
    case_id: str = "case-001",
    metrics: dict[int, RetrievalMetrics] | None = None,
    latency_ms: float = 10.0,
    retrieved_chunk_ids: tuple[str, ...] = ("chunk-001",),
) -> EvaluationCaseResult:
    """Create a valid successful case result."""
    return EvaluationCaseResult(
        case_id=case_id,
        status=EvaluationCaseStatus.SUCCESS,
        retrieved_chunk_ids=retrieved_chunk_ids,
        metrics=metrics if metrics is not None else {1: make_metrics()},
        latency_ms=latency_ms,
    )


def make_failed_result(
    case_id: str = "case-002",
    latency_ms: float = 20.0,
) -> EvaluationCaseResult:
    """Create a valid failed case result."""
    return EvaluationCaseResult(
        case_id=case_id,
        status=EvaluationCaseStatus.FAILED,
        retrieved_chunk_ids=(),
        metrics={},
        latency_ms=latency_ms,
        error_type="RuntimeError",
        error_message="Simulated retrieval failure",
    )


def make_dataset_result(
    case_results: tuple[EvaluationCaseResult, ...] | None = None,
    cutoffs: tuple[int, ...] = (1,),
    aggregate_metrics: dict[int, RetrievalMetrics] | None = None,
    average_latency_ms: float = 10.0,
) -> EvaluationDatasetResult:
    """Create a valid dataset result."""
    results = (
        case_results
        if case_results is not None
        else (make_successful_result(),)
    )

    aggregates = (
        aggregate_metrics
        if aggregate_metrics is not None
        else {1: make_metrics()}
    )

    return EvaluationDatasetResult(
        dataset_name="Retrieval benchmark",
        case_results=results,
        cutoffs=cutoffs,
        aggregate_metrics=aggregates,
        average_latency_ms=average_latency_ms,
    )


class TestRetrievalMetrics:
    """Tests for individual retrieval metric values."""

    def test_normalizes_integer_values_to_float(self):
        metrics = RetrievalMetrics(
            precision=1,
            recall=0,
            reciprocal_rank=1,
        )

        assert metrics.precision == 1.0
        assert metrics.recall == 0.0
        assert metrics.reciprocal_rank == 1.0

    def test_rejects_boolean_metric(self):
        with pytest.raises(TypeError):
            RetrievalMetrics(
                precision=True,
                recall=0.5,
                reciprocal_rank=0.5,
            )

    def test_rejects_metric_outside_valid_range(self):
        with pytest.raises(ValueError):
            RetrievalMetrics(
                precision=1.1,
                recall=0.5,
                reciprocal_rank=0.5,
            )


class TestEvaluationCaseResult:
    """Tests for individual evaluation outcomes."""

    def test_creates_successful_result(self):
        result = make_successful_result()

        assert result.status is EvaluationCaseStatus.SUCCESS
        assert result.metrics[1].precision == 1.0
        assert result.retrieved_chunk_ids == ("chunk-001",)

    def test_allows_successful_empty_retrieval(self):
        zero_metrics = {
            1: make_metrics(
                precision=0.0,
                recall=0.0,
                reciprocal_rank=0.0,
            )
        }

        result = make_successful_result(
            retrieved_chunk_ids=(),
            metrics=zero_metrics,
        )

        assert result.status is EvaluationCaseStatus.SUCCESS
        assert result.retrieved_chunk_ids == ()
        assert result.metrics[1].precision == 0.0
        assert result.metrics[1].recall == 0.0
        assert result.metrics[1].reciprocal_rank == 0.0

    def test_rejects_successful_result_without_metrics(self):
        with pytest.raises(ValueError, match="must contain quality metrics"):
            EvaluationCaseResult(
                case_id="case-001",
                status=EvaluationCaseStatus.SUCCESS,
                retrieved_chunk_ids=(),
                metrics={},
                latency_ms=1.0,
            )

    def test_rejects_duplicate_retrieved_chunk_ids(self):
        with pytest.raises(ValueError, match="Duplicate retrieved chunk ID"):
            make_successful_result(
                retrieved_chunk_ids=("chunk-001", "chunk-001"),
            )

    def test_rejects_empty_retrieved_chunk_id(self):
        with pytest.raises(ValueError, match="non-empty strings"):
            make_successful_result(retrieved_chunk_ids=(" ",))

    def test_rejects_failed_result_with_metrics(self):
        with pytest.raises(ValueError, match="cannot contain quality metrics"):
            EvaluationCaseResult(
                case_id="case-002",
                status=EvaluationCaseStatus.FAILED,
                retrieved_chunk_ids=(),
                metrics={1: make_metrics()},
                latency_ms=1.0,
                error_type="RuntimeError",
                error_message="Failure",
            )

    def test_failed_result_requires_diagnostic_details(self):
        with pytest.raises(ValueError, match="error type"):
            EvaluationCaseResult(
                case_id="case-002",
                status=EvaluationCaseStatus.FAILED,
                retrieved_chunk_ids=(),
                metrics={},
                latency_ms=1.0,
            )

    def test_normalizes_and_protects_metric_mapping(self):
        metrics = {1: make_metrics()}

        result = make_successful_result(metrics=metrics)

        metrics[2] = make_metrics()

        assert set(result.metrics) == {1}

        with pytest.raises(TypeError):
            result.metrics[2] = make_metrics()

    def test_rejects_boolean_cutoff(self):
        with pytest.raises(TypeError, match="integers"):
            make_successful_result(metrics={True: make_metrics()})


class TestEvaluationDatasetResult:
    """Tests for dataset-level aggregate consistency."""

    def test_creates_valid_dataset_result(self):
        result = make_dataset_result()

        assert result.total_cases == 1
        assert result.successful_cases == 1
        assert result.failed_cases == 0
        assert result.success_rate == 1.0
        assert result.is_successful is True

    def test_rejects_duplicate_case_result_ids(self):
        first = make_successful_result(case_id="duplicate")
        second = make_successful_result(case_id="duplicate")

        with pytest.raises(ValueError, match="case IDs must be unique"):
            make_dataset_result(
                case_results=(first, second),
                average_latency_ms=10.0,
            )

    def test_rejects_successful_case_missing_configured_cutoff(self):
        result = make_successful_result(
            metrics={1: make_metrics()},
        )

        with pytest.raises(ValueError, match="every configured cutoff"):
            make_dataset_result(
                case_results=(result,),
                cutoffs=(1, 3),
                aggregate_metrics={
                    1: make_metrics(),
                    3: make_metrics(),
                },
            )

    def test_rejects_missing_aggregate_cutoff(self):
        result = make_successful_result(
            metrics={
                1: make_metrics(),
                3: make_metrics(),
            },
        )

        with pytest.raises(ValueError, match="every configured cutoff"):
            make_dataset_result(
                case_results=(result,),
                cutoffs=(1, 3),
                aggregate_metrics={1: make_metrics()},
            )

    def test_rejects_incorrect_aggregate_metrics(self):
        result = make_successful_result(
            metrics={1: make_metrics(precision=1.0)},
        )

        with pytest.raises(ValueError, match="macro-average"):
            make_dataset_result(
                case_results=(result,),
                aggregate_metrics={
                    1: make_metrics(precision=0.5),
                },
            )

    def test_rejects_incorrect_average_latency(self):
        with pytest.raises(ValueError, match="mean latency"):
            make_dataset_result(average_latency_ms=99.0)

    def test_all_failed_cases_require_empty_aggregates(self):
        failed = make_failed_result()

        result = make_dataset_result(
            case_results=(failed,),
            aggregate_metrics={},
            average_latency_ms=20.0,
        )

        assert result.successful_cases == 0
        assert result.failed_cases == 1
        assert result.success_rate == 0.0
        assert result.aggregate_metrics == {}

    def test_rejects_aggregates_when_all_cases_failed(self):
        failed = make_failed_result()

        with pytest.raises(ValueError, match="when all cases fail"):
            make_dataset_result(
                case_results=(failed,),
                aggregate_metrics={1: make_metrics()},
                average_latency_ms=20.0,
            )

    def test_aggregate_latency_includes_failed_cases(self):
        successful = make_successful_result(latency_ms=10.0)
        failed = make_failed_result(latency_ms=30.0)

        result = make_dataset_result(
            case_results=(successful, failed),
            aggregate_metrics={1: make_metrics()},
            average_latency_ms=20.0,
        )

        assert result.average_latency_ms == 20.0
        assert result.success_rate == 0.5

    def test_protects_aggregate_mapping(self):
        aggregates = {1: make_metrics()}

        result = make_dataset_result(aggregate_metrics=aggregates)

        aggregates.clear()

        assert 1 in result.aggregate_metrics

        with pytest.raises(TypeError):
            result.aggregate_metrics[2] = make_metrics()
