
"""Tests for persisted retrieval evaluation run comparisons."""

from datetime import UTC, datetime

import pytest

from plugrag.application.evaluation import (
    EvaluationCaseComparison,
    EvaluationCaseStatus,
    EvaluationCaseTransition,
    EvaluationComparisonError,
    EvaluationComparisonService,
    EvaluationDatasetResult,
    EvaluationRun,
    EvaluationRunNotFoundError,
    RetrievalMetricDelta,
    RetrievalMetrics,
)
from plugrag.application.evaluation.evaluation_result import (
    EvaluationCaseResult,
)


class FakeEvaluationRepository:
    """In-memory implementation of the evaluation repository contract."""

    def __init__(self, runs=()):
        self.runs = {run.run_id: run for run in runs}

    def get(self, run_id):
        """Retrieve an evaluation run by its identifier."""
        return self.runs.get(run_id)

    def list_runs(self):
        """Return all stored runs."""
        return tuple(self.runs.values())

    def save(self, run):
        """Store an evaluation run."""
        self.runs[run.run_id] = run

    def delete(self, run_id):
        """Remove a run and indicate whether it existed."""
        return self.runs.pop(run_id, None) is not None


def make_successful_case(
    case_id,
    *,
    precision=0.8,
    recall=0.6,
    reciprocal_rank=1.0,
    latency_ms=10.0,
):
    """Create a successful case with metrics at cutoffs 1 and 3."""

    return EvaluationCaseResult(
        case_id=case_id,
        status=EvaluationCaseStatus.SUCCESS,
        retrieved_chunk_ids=("chunk-a", "chunk-b"),
        metrics={
            1: RetrievalMetrics(
                precision=precision,
                recall=recall,
                reciprocal_rank=reciprocal_rank,
            ),
            3: RetrievalMetrics(
                precision=precision / 2,
                recall=recall,
                reciprocal_rank=reciprocal_rank,
            ),
        },
        latency_ms=latency_ms,
    )


def make_failed_case(case_id, *, latency_ms=20.0):
    """Create a failed case without artificial quality metrics."""

    return EvaluationCaseResult(
        case_id=case_id,
        status=EvaluationCaseStatus.FAILED,
        retrieved_chunk_ids=(),
        metrics={},
        latency_ms=latency_ms,
        error_type="RuntimeError",
        error_message="Simulated retrieval failure.",
    )


def make_run(
    run_id,
    cases,
    *,
    dataset_name="retrieval-benchmark-v1",
    cutoffs=(1, 3),
    configuration=None,
):
    """
    Build a valid persisted evaluation run from case results.

    Aggregate metrics follow the application's existing macro-average
    semantics: only successfully evaluated cases contribute to quality
    aggregates, while every attempted case contributes to latency.
    """

    cases = tuple(cases)

    successful_cases = [
        case
        for case in cases
        if case.status is EvaluationCaseStatus.SUCCESS
    ]

    aggregate_metrics = {}

    if successful_cases:
        for cutoff in cutoffs:
            aggregate_metrics[cutoff] = RetrievalMetrics(
                precision=sum(
                    case.metrics[cutoff].precision
                    for case in successful_cases
                ) / len(successful_cases),
                recall=sum(
                    case.metrics[cutoff].recall
                    for case in successful_cases
                ) / len(successful_cases),
                reciprocal_rank=sum(
                    case.metrics[cutoff].reciprocal_rank
                    for case in successful_cases
                ) / len(successful_cases),
            )

    result = EvaluationDatasetResult(
        dataset_name=dataset_name,
        case_results=cases,
        cutoffs=cutoffs,
        aggregate_metrics=aggregate_metrics,
        average_latency_ms=(
            sum(case.latency_ms for case in cases) / len(cases)
        ),
    )

    return EvaluationRun(
        result=result,
        run_id=run_id,
        created_at=datetime(2026, 12, 20, 9, 30, tzinfo=UTC),
        configuration=configuration or {},
    )


def make_service(*runs):
    """Build the comparison service with an in-memory repository."""

    repository = FakeEvaluationRepository(runs)

    return EvaluationComparisonService(repository), repository


class TestEvaluationComparisonServiceConfiguration:
    """Validate comparison service construction."""

    def test_rejects_repository_without_required_methods(self):
        with pytest.raises(TypeError, match="EvaluationRepository contract"):
            EvaluationComparisonService(object())


class TestEvaluationComparisonServiceValidation:
    """Validate run identifiers and benchmark compatibility."""

    def test_rejects_non_string_run_id(self):
        baseline = make_run(
            "baseline",
            [make_successful_case("case-1")],
        )
        candidate = make_run(
            "candidate",
            [make_successful_case("case-1")],
        )
        service, _ = make_service(baseline, candidate)

        with pytest.raises(TypeError, match="baseline_run_id"):
            service.compare(123, "candidate")

    def test_rejects_empty_run_id(self):
        baseline = make_run(
            "baseline",
            [make_successful_case("case-1")],
        )
        service, _ = make_service(baseline)

        with pytest.raises(ValueError, match="candidate_run_id"):
            service.compare("baseline", " ")

    def test_rejects_comparing_a_run_against_itself(self):
        baseline = make_run(
            "baseline",
            [make_successful_case("case-1")],
        )
        service, _ = make_service(baseline)

        with pytest.raises(ValueError, match="itself"):
            service.compare("baseline", "baseline")

    def test_raises_for_missing_baseline(self):
        candidate = make_run(
            "candidate",
            [make_successful_case("case-1")],
        )
        service, _ = make_service(candidate)

        with pytest.raises(EvaluationRunNotFoundError, match="missing"):
            service.compare("missing", "candidate")

    def test_raises_for_missing_candidate(self):
        baseline = make_run(
            "baseline",
            [make_successful_case("case-1")],
        )
        service, _ = make_service(baseline)

        with pytest.raises(EvaluationRunNotFoundError, match="missing"):
            service.compare("baseline", "missing")

    def test_rejects_different_dataset_names(self):
        baseline = make_run(
            "baseline",
            [make_successful_case("case-1")],
            dataset_name="benchmark-a",
        )
        candidate = make_run(
            "candidate",
            [make_successful_case("case-1")],
            dataset_name="benchmark-b",
        )
        service, _ = make_service(baseline, candidate)

        with pytest.raises(
            EvaluationComparisonError,
            match="different datasets",
        ):
            service.compare("baseline", "candidate")

    def test_rejects_different_case_id_sets(self):
        baseline = make_run(
            "baseline",
            [make_successful_case("case-1")],
        )
        candidate = make_run(
            "candidate",
            [make_successful_case("case-2")],
        )
        service, _ = make_service(baseline, candidate)

        with pytest.raises(
            EvaluationComparisonError,
            match="case ID sets",
        ):
            service.compare("baseline", "candidate")

    def test_rejects_different_metric_cutoffs(self):
        baseline = make_run(
            "baseline",
            [make_successful_case("case-1")],
            cutoffs=(1, 3),
        )

        # Failed cases do not require quality metrics, so this candidate
        # remains valid even though it uses a different cutoff configuration.
        candidate = make_run(
            "candidate",
            [make_failed_case("case-1")],
            cutoffs=(1,),
        )

        service, _ = make_service(baseline, candidate)

        with pytest.raises(
            EvaluationComparisonError,
            match="metric cutoffs",
        ):
            service.compare("baseline", "candidate")

    def test_case_order_does_not_affect_compatibility(self):
        baseline = make_run(
            "baseline",
            [
                make_successful_case("case-1"),
                make_successful_case("case-2"),
            ],
        )
        candidate = make_run(
            "candidate",
            [
                make_successful_case("case-2"),
                make_successful_case("case-1"),
            ],
        )
        service, _ = make_service(baseline, candidate)

        comparison = service.compare("baseline", "candidate")

        # Comparison output follows baseline case ordering.
        assert [case.case_id for case in comparison.case_comparisons] == [
            "case-1",
            "case-2",
        ]


class TestEvaluationComparisonServiceMetrics:
    """Validate aggregate and per-case metric comparisons."""

    def test_calculates_candidate_minus_baseline_metric_deltas(self):
        baseline = make_run(
            "baseline",
            [
                make_successful_case(
                    "case-1",
                    precision=0.4,
                    recall=0.5,
                    reciprocal_rank=0.5,
                    latency_ms=20,
                ),
            ],
        )
        candidate = make_run(
            "candidate",
            [
                make_successful_case(
                    "case-1",
                    precision=0.8,
                    recall=0.7,
                    reciprocal_rank=1.0,
                    latency_ms=15,
                ),
            ],
        )
        service, _ = make_service(baseline, candidate)

        comparison = service.compare("baseline", "candidate")

        aggregate = comparison.aggregate_metric_deltas[1]

        assert aggregate.precision == pytest.approx(0.4)
        assert aggregate.recall == pytest.approx(0.2)
        assert aggregate.reciprocal_rank == pytest.approx(0.5)

        case_delta = comparison.case_comparisons[0].metric_deltas[1]

        assert case_delta.precision == pytest.approx(0.4)
        assert case_delta.recall == pytest.approx(0.2)
        assert case_delta.reciprocal_rank == pytest.approx(0.5)

    def test_reports_negative_quality_delta_as_a_regression(self):
        baseline = make_run(
            "baseline",
            [make_successful_case("case-1", precision=0.9)],
        )
        candidate = make_run(
            "candidate",
            [make_successful_case("case-1", precision=0.4)],
        )
        service, _ = make_service(baseline, candidate)

        comparison = service.compare("baseline", "candidate")

        assert comparison.aggregate_metric_deltas[1].precision == pytest.approx(
            -0.5
        )

    def test_omits_aggregate_quality_delta_when_baseline_has_no_successes(self):
        baseline = make_run(
            "baseline",
            [make_failed_case("case-1")],
        )
        candidate = make_run(
            "candidate",
            [make_successful_case("case-1")],
        )
        service, _ = make_service(baseline, candidate)

        comparison = service.compare("baseline", "candidate")

        assert comparison.aggregate_metric_deltas == {}
        assert comparison.case_comparisons[0].metric_deltas == {}

    def test_omits_aggregate_quality_delta_when_candidate_has_no_successes(self):
        baseline = make_run(
            "baseline",
            [make_successful_case("case-1")],
        )
        candidate = make_run(
            "candidate",
            [make_failed_case("case-1")],
        )
        service, _ = make_service(baseline, candidate)

        comparison = service.compare("baseline", "candidate")

        assert comparison.aggregate_metric_deltas == {}
        assert comparison.case_comparisons[0].metric_deltas == {}


class TestEvaluationComparisonServiceCaseTransitions:
    """Validate case-level success and failure transitions."""

    @pytest.mark.parametrize(
        ("baseline_case", "candidate_case", "expected_transition"),
        [
            (
                make_successful_case("case-1"),
                make_successful_case("case-1"),
                EvaluationCaseTransition.BOTH_SUCCEEDED,
            ),
            (
                make_failed_case("case-1"),
                make_failed_case("case-1"),
                EvaluationCaseTransition.PERSISTENT_FAILURE,
            ),
            (
                make_failed_case("case-1"),
                make_successful_case("case-1"),
                EvaluationCaseTransition.RECOVERED,
            ),
            (
                make_successful_case("case-1"),
                make_failed_case("case-1"),
                EvaluationCaseTransition.REGRESSED,
            ),
        ],
    )
    def test_classifies_case_transitions(
        self,
        baseline_case,
        candidate_case,
        expected_transition,
    ):
        baseline = make_run("baseline", [baseline_case])
        candidate = make_run("candidate", [candidate_case])
        service, _ = make_service(baseline, candidate)

        comparison = service.compare("baseline", "candidate")

        assert (
            comparison.case_comparisons[0].transition
            is expected_transition
        )

    def test_reports_recoveries_and_regressions(self):
        baseline = make_run(
            "baseline",
            [
                make_failed_case("recovered"),
                make_successful_case("regressed"),
                make_failed_case("persistent"),
            ],
        )
        candidate = make_run(
            "candidate",
            [
                make_successful_case("recovered"),
                make_failed_case("regressed"),
                make_failed_case("persistent"),
            ],
        )
        service, _ = make_service(baseline, candidate)

        comparison = service.compare("baseline", "candidate")

        assert comparison.recovered_cases == 1
        assert comparison.regressed_cases == 1
        assert comparison.persistent_failure_cases == 1
        assert comparison.comparable_successful_cases == 0


class TestEvaluationComparisonServiceReliability:
    """Validate latency, success-rate, and failure-count differences."""

    def test_calculates_latency_and_reliability_deltas(self):
        baseline = make_run(
            "baseline",
            [
                make_successful_case("case-1", latency_ms=20),
                make_failed_case("case-2", latency_ms=40),
            ],
        )
        candidate = make_run(
            "candidate",
            [
                make_successful_case("case-1", latency_ms=10),
                make_successful_case("case-2", latency_ms=20),
            ],
        )
        service, _ = make_service(baseline, candidate)

        comparison = service.compare("baseline", "candidate")

        assert comparison.baseline_average_latency_ms == pytest.approx(30)
        assert comparison.candidate_average_latency_ms == pytest.approx(15)
        assert comparison.average_latency_delta_ms == pytest.approx(-15)

        assert comparison.baseline_success_rate == pytest.approx(0.5)
        assert comparison.candidate_success_rate == pytest.approx(1.0)
        assert comparison.success_rate_delta == pytest.approx(0.5)

        assert comparison.baseline_failed_cases == 1
        assert comparison.candidate_failed_cases == 0
        assert comparison.failed_cases_delta == -1

    def test_preserves_both_experiment_configurations(self):
        baseline = make_run(
            "baseline",
            [make_successful_case("case-1")],
            configuration={"embedding_model": "model-a"},
        )
        candidate = make_run(
            "candidate",
            [make_successful_case("case-1")],
            configuration={"embedding_model": "model-b"},
        )
        service, _ = make_service(baseline, candidate)

        comparison = service.compare("baseline", "candidate")

        assert (
            comparison.baseline_configuration["embedding_model"]
            == "model-a"
        )
        assert (
            comparison.candidate_configuration["embedding_model"]
            == "model-b"
        )

    def test_comparison_collections_are_immutable(self):
        baseline = make_run(
            "baseline",
            [make_successful_case("case-1")],
            configuration={"model": "baseline"},
        )
        candidate = make_run(
            "candidate",
            [make_successful_case("case-1")],
            configuration={"model": "candidate"},
        )
        service, _ = make_service(baseline, candidate)

        comparison = service.compare("baseline", "candidate")

        with pytest.raises(TypeError):
            comparison.aggregate_metric_deltas[1] = RetrievalMetricDelta(
                precision=0,
                recall=0,
                reciprocal_rank=0,
            )

        with pytest.raises(TypeError):
            comparison.baseline_configuration["model"] = "modified"

        with pytest.raises(TypeError):
            comparison.case_comparisons[0].metric_deltas[1] = (
                RetrievalMetricDelta(
                    precision=0,
                    recall=0,
                    reciprocal_rank=0,
                )
            )


class TestEvaluationComparisonModels:
    """Validate comparison model invariants independently of the service."""

    def test_rejects_inconsistent_case_transition(self):
        with pytest.raises(ValueError, match="does not match"):
            EvaluationCaseComparison(
                case_id="case-1",
                baseline_status=EvaluationCaseStatus.FAILED,
                candidate_status=EvaluationCaseStatus.SUCCESS,
                transition=EvaluationCaseTransition.REGRESSED,
                baseline_latency_ms=10,
                candidate_latency_ms=12,
                latency_delta_ms=2,
                metric_deltas={},
            )

    def test_rejects_non_finite_metric_delta(self):
        with pytest.raises(ValueError, match="finite"):
            RetrievalMetricDelta(
                precision=float("nan"),
                recall=0,
                reciprocal_rank=0,
            )

    def test_rejects_inconsistent_latency_delta(self):
        with pytest.raises(ValueError, match="Latency delta"):
            EvaluationCaseComparison(
                case_id="case-1",
                baseline_status=EvaluationCaseStatus.FAILED,
                candidate_status=EvaluationCaseStatus.FAILED,
                transition=EvaluationCaseTransition.PERSISTENT_FAILURE,
                baseline_latency_ms=10,
                candidate_latency_ms=20,
                latency_delta_ms=5,
                metric_deltas={},
            )
