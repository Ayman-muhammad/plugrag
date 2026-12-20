
"""
Application service for comparing persisted retrieval evaluation runs.

The service depends only on the application-owned EvaluationRepository
contract. It does not know how runs are stored or which infrastructure
adapter provides persistence.

Comparison compatibility requirements:
    - Both runs must exist.
    - The runs must be distinct.
    - Dataset names must match.
    - Case ID sets must match exactly.
    - Configured metric cutoffs must match exactly.

Important limitation:
EvaluationRun currently persists evaluation results and configuration,
but not the original query text or ground-truth relevant chunk IDs.
Matching dataset names and case IDs therefore cannot prove that the
underlying dataset contents are identical. Dataset content consistency
remains the caller's responsibility until dataset fingerprinting is added.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from plugrag.application.evaluation.comparison_result import (
    EvaluationCaseComparison,
    EvaluationCaseTransition,
    EvaluationComparisonResult,
    RetrievalMetricDelta,
)
from plugrag.application.evaluation.evaluation_repository import (
    EvaluationRepository,
)
from plugrag.application.evaluation.evaluation_result import (
    EvaluationCaseStatus,
)
from plugrag.application.evaluation.evaluation_run import EvaluationRun


class EvaluationComparisonError(ValueError):
    """Raised when two persisted runs cannot be compared safely."""


class EvaluationRunNotFoundError(LookupError):
    """Raised when a requested evaluation run does not exist."""


class EvaluationComparisonService:
    """
    Compare two persisted evaluation runs.

    Parameters
    ----------
    evaluation_repository:
        An implementation of the application-owned EvaluationRepository
        contract. The service uses its get() operation to load the runs.
    """

    def __init__(
        self,
        evaluation_repository: EvaluationRepository,
    ) -> None:
        if evaluation_repository is None:
            raise ValueError("evaluation_repository cannot be None.")

        required_methods = ("save", "get", "list_runs", "delete")
        missing_methods = [
            method_name
            for method_name in required_methods
            if not callable(getattr(evaluation_repository, method_name, None))
        ]

        if missing_methods:
            raise TypeError(
                "evaluation_repository does not satisfy the "
                "EvaluationRepository contract. Missing callable methods: "
                + ", ".join(missing_methods)
            )

        self._evaluation_repository = evaluation_repository

    def compare(
        self,
        baseline_run_id: str,
        candidate_run_id: str,
    ) -> EvaluationComparisonResult:
        """
        Compare a candidate run against a baseline run.

        All deltas are candidate-minus-baseline. Positive retrieval-quality
        deltas indicate improvement. Positive latency and failure-count
        deltas indicate increased cost or reduced reliability.
        """
        self._validate_run_id(baseline_run_id, "baseline_run_id")
        self._validate_run_id(candidate_run_id, "candidate_run_id")

        if baseline_run_id == candidate_run_id:
            raise EvaluationComparisonError(
                "A run cannot be compared against itself."
            )

        baseline_run = self._get_run(baseline_run_id)
        candidate_run = self._get_run(candidate_run_id)

        self._validate_compatibility(baseline_run, candidate_run)

        baseline_result = baseline_run.result
        candidate_result = candidate_run.result

        candidate_cases = {
            case_result.case_id: case_result
            for case_result in candidate_result.case_results
        }

        # Preserve baseline ordering for deterministic comparison output.
        # Matching is performed by case ID, not by list position.
        case_comparisons = tuple(
            self._compare_case(
                case_id=baseline_case.case_id,
                baseline_case=baseline_case,
                candidate_case=candidate_cases[baseline_case.case_id],
                cutoffs=tuple(baseline_result.cutoffs),
            )
            for baseline_case in baseline_result.case_results
        )

        aggregate_metric_deltas = self._compare_aggregate_metrics(
            baseline_result.aggregate_metrics,
            candidate_result.aggregate_metrics,
            tuple(baseline_result.cutoffs),
        )

        baseline_latency = float(baseline_result.average_latency_ms)
        candidate_latency = float(candidate_result.average_latency_ms)

        baseline_success_rate = float(baseline_result.success_rate)
        candidate_success_rate = float(candidate_result.success_rate)

        baseline_failed_cases = int(baseline_result.failed_cases)
        candidate_failed_cases = int(candidate_result.failed_cases)

        return EvaluationComparisonResult(
            baseline_run_id=baseline_run.run_id,
            candidate_run_id=candidate_run.run_id,
            dataset_name=baseline_result.dataset_name,
            cutoffs=tuple(baseline_result.cutoffs),
            baseline_configuration=baseline_run.configuration,
            candidate_configuration=candidate_run.configuration,
            aggregate_metric_deltas=aggregate_metric_deltas,
            case_comparisons=case_comparisons,
            baseline_average_latency_ms=baseline_latency,
            candidate_average_latency_ms=candidate_latency,
            average_latency_delta_ms=candidate_latency - baseline_latency,
            baseline_success_rate=baseline_success_rate,
            candidate_success_rate=candidate_success_rate,
            success_rate_delta=(
                candidate_success_rate - baseline_success_rate
            ),
            baseline_failed_cases=baseline_failed_cases,
            candidate_failed_cases=candidate_failed_cases,
            failed_cases_delta=(
                candidate_failed_cases - baseline_failed_cases
            ),
        )

    @staticmethod
    def _validate_run_id(run_id: str, field_name: str) -> None:
        """Validate an externally supplied run identifier."""
        if not isinstance(run_id, str):
            raise TypeError(f"{field_name} must be a string.")

        if not run_id.strip():
            raise ValueError(f"{field_name} must not be empty.")

    def _get_run(self, run_id: str) -> EvaluationRun:
        """Load a run and report missing records with a domain-specific error."""
        try:
            run = self._evaluation_repository.get(run_id)
        except Exception as exc:
            raise EvaluationComparisonError(
                f"Unable to retrieve evaluation run {run_id!r}."
            ) from exc

        if run is None:
            raise EvaluationRunNotFoundError(
                f"Evaluation run {run_id!r} was not found."
            )

        if not isinstance(run, EvaluationRun):
            raise EvaluationComparisonError(
                "EvaluationRepository returned an object that is not an "
                "EvaluationRun."
            )

        return run

    @staticmethod
    def _validate_compatibility(
        baseline_run: EvaluationRun,
        candidate_run: EvaluationRun,
    ) -> None:
        """Reject comparisons that would produce misleading results."""
        baseline_result = baseline_run.result
        candidate_result = candidate_run.result

        if baseline_result.dataset_name != candidate_result.dataset_name:
            raise EvaluationComparisonError(
                "Cannot compare different datasets: dataset names do not match."
            )

        baseline_case_ids = {
            case_result.case_id for case_result in baseline_result.case_results
        }
        candidate_case_ids = {
            case_result.case_id for case_result in candidate_result.case_results
        }

        if baseline_case_ids != candidate_case_ids:
            missing_from_candidate = sorted(
                baseline_case_ids - candidate_case_ids
            )
            missing_from_baseline = sorted(
                candidate_case_ids - baseline_case_ids
            )

            raise EvaluationComparisonError(
                "Evaluation runs contain different case ID sets. "
                f"Missing from candidate: {missing_from_candidate}; "
                f"missing from baseline: {missing_from_baseline}."
            )

        if tuple(baseline_result.cutoffs) != tuple(candidate_result.cutoffs):
            raise EvaluationComparisonError(
                "Evaluation runs use different metric cutoffs."
            )

    @staticmethod
    def _compare_case(
        *,
        case_id: str,
        baseline_case: Any,
        candidate_case: Any,
        cutoffs: tuple[int, ...],
    ) -> EvaluationCaseComparison:
        """Compare one case while respecting its execution statuses."""
        baseline_status = baseline_case.status
        candidate_status = candidate_case.status

        transition = EvaluationComparisonService._derive_transition(
            baseline_status,
            candidate_status,
        )

        baseline_latency = float(baseline_case.latency_ms)
        candidate_latency = float(candidate_case.latency_ms)

        metric_deltas: dict[int, RetrievalMetricDelta] = {}

        # Retrieval-quality differences are meaningful only when both
        # executions succeeded and produced metrics for the same cutoff.
        if transition is EvaluationCaseTransition.BOTH_SUCCEEDED:
            for cutoff in cutoffs:
                baseline_metrics = baseline_case.metrics[cutoff]
                candidate_metrics = candidate_case.metrics[cutoff]

                metric_deltas[cutoff] = RetrievalMetricDelta(
                    precision=(
                        candidate_metrics.precision - baseline_metrics.precision
                    ),
                    recall=(
                        candidate_metrics.recall - baseline_metrics.recall
                    ),
                    reciprocal_rank=(
                        candidate_metrics.reciprocal_rank
                        - baseline_metrics.reciprocal_rank
                    ),
                )

        return EvaluationCaseComparison(
            case_id=case_id,
            baseline_status=baseline_status,
            candidate_status=candidate_status,
            transition=transition,
            baseline_latency_ms=baseline_latency,
            candidate_latency_ms=candidate_latency,
            latency_delta_ms=candidate_latency - baseline_latency,
            metric_deltas=metric_deltas,
        )

    @staticmethod
    def _derive_transition(
        baseline_status: EvaluationCaseStatus,
        candidate_status: EvaluationCaseStatus,
    ) -> EvaluationCaseTransition:
        """Map two execution statuses to an explicit transition."""
        baseline_succeeded = baseline_status is EvaluationCaseStatus.SUCCESS
        candidate_succeeded = candidate_status is EvaluationCaseStatus.SUCCESS

        if baseline_succeeded and candidate_succeeded:
            return EvaluationCaseTransition.BOTH_SUCCEEDED

        if not baseline_succeeded and not candidate_succeeded:
            return EvaluationCaseTransition.PERSISTENT_FAILURE

        if not baseline_succeeded and candidate_succeeded:
            return EvaluationCaseTransition.RECOVERED

        return EvaluationCaseTransition.REGRESSED

    @staticmethod
    def _compare_aggregate_metrics(
        baseline_metrics: Mapping[int, Any],
        candidate_metrics: Mapping[int, Any],
        cutoffs: tuple[int, ...],
    ) -> dict[int, RetrievalMetricDelta]:
        """
        Calculate aggregate metric deltas when both runs have aggregates.

        Dataset aggregates are calculated from successful cases only. If
        either run has no successful cases, an aggregate comparison is not
        mathematically available. Return no aggregate deltas rather than
        treating missing metrics as zero.

        When both aggregates exist, their values should be interpreted
        alongside the recovery and regression counts in the result.
        """
        if not baseline_metrics or not candidate_metrics:
            return {}

        if set(baseline_metrics) != set(candidate_metrics):
            raise EvaluationComparisonError(
                "Aggregate metric mappings contain different cutoffs."
            )

        if set(baseline_metrics) != set(cutoffs):
            raise EvaluationComparisonError(
                "Aggregate metric mappings do not match configured cutoffs."
            )

        deltas: dict[int, RetrievalMetricDelta] = {}

        for cutoff in cutoffs:
            baseline = baseline_metrics[cutoff]
            candidate = candidate_metrics[cutoff]

            deltas[cutoff] = RetrievalMetricDelta(
                precision=candidate.precision - baseline.precision,
                recall=candidate.recall - baseline.recall,
                reciprocal_rank=(
                    candidate.reciprocal_rank - baseline.reciprocal_rank
                ),
            )

        return deltas
