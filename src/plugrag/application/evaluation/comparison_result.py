
"""
Immutable result models for persisted evaluation-run comparisons.

The comparison layer distinguishes retrieval quality from execution
reliability:

- Quality metrics are comparable only when both versions of a case
  completed successfully.
- Latency remains comparable whenever both runs attempted the case.
- Failed cases are represented by explicit transitions rather than
  artificial zero-valued retrieval metrics.

All deltas use the convention:

    delta = candidate - baseline

Positive retrieval-quality deltas indicate improvement.
Positive latency and failure-count deltas indicate increased cost
or reduced reliability.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType

from plugrag.application.evaluation.evaluation_result import (
    EvaluationCaseStatus,
)


class EvaluationCaseTransition(str, Enum):
    """Describe how a case's execution outcome changed between two runs."""

    BOTH_SUCCEEDED = "both_succeeded"
    PERSISTENT_FAILURE = "persistent_failure"
    RECOVERED = "recovered"
    REGRESSED = "regressed"


@dataclass(frozen=True, slots=True)
class RetrievalMetricDelta:
    """
    Metric differences for one evaluation cutoff.

    Field names intentionally match the existing RetrievalMetrics model:
    precision, recall, and reciprocal_rank.

    Unlike original retrieval metrics, deltas may be negative.
    """

    precision: float
    recall: float
    reciprocal_rank: float

    def __post_init__(self) -> None:
        """Reject non-numeric and non-finite metric differences."""
        for field_name in ("precision", "recall", "reciprocal_rank"):
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{field_name} must be a numeric value.")

            if not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite.")

            object.__setattr__(self, field_name, float(value))

    @property
    def precision_at_k(self) -> float:
        """Descriptive alias for the Precision@K delta."""
        return self.precision

    @property
    def recall_at_k(self) -> float:
        """Descriptive alias for the Recall@K delta."""
        return self.recall

    @property
    def reciprocal_rank_at_k(self) -> float:
        """Descriptive alias for the MRR delta."""
        return self.reciprocal_rank


def _expected_transition(
    baseline_status: EvaluationCaseStatus,
    candidate_status: EvaluationCaseStatus,
) -> EvaluationCaseTransition:
    """Derive the only valid transition for a pair of case statuses."""
    baseline_succeeded = baseline_status is EvaluationCaseStatus.SUCCESS
    candidate_succeeded = candidate_status is EvaluationCaseStatus.SUCCESS

    if baseline_succeeded and candidate_succeeded:
        return EvaluationCaseTransition.BOTH_SUCCEEDED

    if not baseline_succeeded and not candidate_succeeded:
        return EvaluationCaseTransition.PERSISTENT_FAILURE

    if not baseline_succeeded and candidate_succeeded:
        return EvaluationCaseTransition.RECOVERED

    return EvaluationCaseTransition.REGRESSED


@dataclass(frozen=True, slots=True)
class EvaluationCaseComparison:
    """Immutable comparison of one case across two evaluation runs."""

    case_id: str
    baseline_status: EvaluationCaseStatus
    candidate_status: EvaluationCaseStatus
    transition: EvaluationCaseTransition
    baseline_latency_ms: float
    candidate_latency_ms: float
    latency_delta_ms: float
    metric_deltas: Mapping[int, RetrievalMetricDelta] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Validate transition consistency and freeze metric differences."""
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("case_id must be a non-empty string.")

        if not isinstance(self.baseline_status, EvaluationCaseStatus):
            raise TypeError("baseline_status must be an EvaluationCaseStatus.")

        if not isinstance(self.candidate_status, EvaluationCaseStatus):
            raise TypeError("candidate_status must be an EvaluationCaseStatus.")

        if not isinstance(self.transition, EvaluationCaseTransition):
            raise TypeError("transition must be an EvaluationCaseTransition.")

        expected = _expected_transition(
            self.baseline_status,
            self.candidate_status,
        )
        if self.transition is not expected:
            raise ValueError(
                "The supplied transition does not match the case statuses."
            )

        for field_name in (
            "baseline_latency_ms",
            "candidate_latency_ms",
            "latency_delta_ms",
        ):
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{field_name} must be numeric.")

            if not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite.")

            object.__setattr__(self, field_name, float(value))

        if self.baseline_latency_ms < 0:
            raise ValueError("baseline_latency_ms cannot be negative.")

        if self.candidate_latency_ms < 0:
            raise ValueError("candidate_latency_ms cannot be negative.")

        expected_latency_delta = (
            self.candidate_latency_ms - self.baseline_latency_ms
        )
        if not math.isclose(
            self.latency_delta_ms,
            expected_latency_delta,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "Latency delta must equal candidate latency minus "
                "baseline latency."
            )

        if not isinstance(self.metric_deltas, Mapping):
            raise TypeError("metric_deltas must be a mapping.")

        frozen_deltas: dict[int, RetrievalMetricDelta] = {}

        for cutoff, delta in self.metric_deltas.items():
            if isinstance(cutoff, bool) or not isinstance(cutoff, int):
                raise TypeError("Metric cutoffs must be integers.")

            if cutoff <= 0:
                raise ValueError("Metric cutoffs must be positive.")

            if not isinstance(delta, RetrievalMetricDelta):
                raise TypeError(
                    "Every metric_deltas value must be a RetrievalMetricDelta."
                )

            frozen_deltas[cutoff] = delta

        if (
            self.transition is not EvaluationCaseTransition.BOTH_SUCCEEDED
            and frozen_deltas
        ):
            raise ValueError(
                "Metric deltas are only valid when both case executions "
                "succeeded."
            )

        object.__setattr__(
            self,
            "metric_deltas",
            MappingProxyType(frozen_deltas),
        )

    @property
    def is_comparable(self) -> bool:
        """Whether retrieval-quality metrics can be compared for this case."""
        return self.transition is EvaluationCaseTransition.BOTH_SUCCEEDED


@dataclass(frozen=True, slots=True)
class EvaluationComparisonResult:
    """
    Immutable comparison between a baseline run and a candidate run.

    This model reports differences. It intentionally does not declare a
    universally superior run. Quality, latency, and execution reliability
    must be interpreted together.
    """

    baseline_run_id: str
    candidate_run_id: str
    dataset_name: str
    cutoffs: tuple[int, ...]
    baseline_configuration: Mapping[str, object]
    candidate_configuration: Mapping[str, object]
    aggregate_metric_deltas: Mapping[int, RetrievalMetricDelta]
    case_comparisons: tuple[EvaluationCaseComparison, ...]
    baseline_average_latency_ms: float
    candidate_average_latency_ms: float
    average_latency_delta_ms: float
    baseline_success_rate: float
    candidate_success_rate: float
    success_rate_delta: float
    baseline_failed_cases: int
    candidate_failed_cases: int
    failed_cases_delta: int

    def __post_init__(self) -> None:
        """Validate aggregate values and make collections immutable."""
        for field_name in (
            "baseline_run_id",
            "candidate_run_id",
            "dataset_name",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")

        if self.baseline_run_id == self.candidate_run_id:
            raise ValueError("Baseline and candidate run IDs must differ.")

        if not isinstance(self.cutoffs, tuple):
            raise TypeError("cutoffs must be a tuple.")

        if not self.cutoffs:
            raise ValueError("cutoffs must be a non-empty tuple.")

        if any(
            isinstance(cutoff, bool) or not isinstance(cutoff, int)
            for cutoff in self.cutoffs
        ):
            raise TypeError("Every cutoff must be an integer.")

        if any(cutoff <= 0 for cutoff in self.cutoffs):
            raise ValueError("Every cutoff must be a positive integer.")

        if len(set(self.cutoffs)) != len(self.cutoffs):
            raise ValueError("cutoffs must not contain duplicates.")

        if not isinstance(self.baseline_configuration, Mapping):
            raise TypeError("baseline_configuration must be a mapping.")

        if not isinstance(self.candidate_configuration, Mapping):
            raise TypeError("candidate_configuration must be a mapping.")

        if not isinstance(self.aggregate_metric_deltas, Mapping):
            raise TypeError("aggregate_metric_deltas must be a mapping.")

        aggregate_deltas: dict[int, RetrievalMetricDelta] = {}

        for cutoff, delta in self.aggregate_metric_deltas.items():
            if isinstance(cutoff, bool) or not isinstance(cutoff, int):
                raise TypeError("Aggregate metric cutoffs must be integers.")

            if cutoff not in self.cutoffs:
                raise ValueError(
                    "Aggregate metric deltas contain an unconfigured cutoff."
                )

            if not isinstance(delta, RetrievalMetricDelta):
                raise TypeError(
                    "Aggregate metric deltas must contain "
                    "RetrievalMetricDelta values."
                )

            aggregate_deltas[cutoff] = delta

        if not isinstance(self.case_comparisons, tuple):
            raise TypeError("case_comparisons must be a tuple.")

        if any(
            not isinstance(item, EvaluationCaseComparison)
            for item in self.case_comparisons
        ):
            raise TypeError(
                "case_comparisons must contain EvaluationCaseComparison values."
            )

        case_ids = [item.case_id for item in self.case_comparisons]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("case_comparisons contains duplicate case IDs.")

        for field_name in (
            "baseline_average_latency_ms",
            "candidate_average_latency_ms",
            "average_latency_delta_ms",
            "baseline_success_rate",
            "candidate_success_rate",
            "success_rate_delta",
        ):
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{field_name} must be numeric.")

            if not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite.")

            object.__setattr__(self, field_name, float(value))

        if self.baseline_average_latency_ms < 0:
            raise ValueError("baseline_average_latency_ms cannot be negative.")

        if self.candidate_average_latency_ms < 0:
            raise ValueError("candidate_average_latency_ms cannot be negative.")

        if not math.isclose(
            self.average_latency_delta_ms,
            self.candidate_average_latency_ms
            - self.baseline_average_latency_ms,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "Average latency delta must equal candidate minus baseline."
            )

        for field_name in ("baseline_success_rate", "candidate_success_rate"):
            value = getattr(self, field_name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be between 0 and 1.")

        if not math.isclose(
            self.success_rate_delta,
            self.candidate_success_rate - self.baseline_success_rate,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "Success rate delta must equal candidate minus baseline."
            )

        for field_name in ("baseline_failed_cases", "candidate_failed_cases"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer.")

            if value < 0:
                raise ValueError(f"{field_name} cannot be negative.")

        if isinstance(self.failed_cases_delta, bool) or not isinstance(
            self.failed_cases_delta, int
        ):
            raise TypeError("failed_cases_delta must be an integer.")

        if self.failed_cases_delta != (
            self.candidate_failed_cases - self.baseline_failed_cases
        ):
            raise ValueError(
                "Failed cases delta must equal candidate minus baseline."
            )

        object.__setattr__(
            self,
            "baseline_configuration",
            MappingProxyType(dict(self.baseline_configuration)),
        )
        object.__setattr__(
            self,
            "candidate_configuration",
            MappingProxyType(dict(self.candidate_configuration)),
        )
        object.__setattr__(
            self,
            "aggregate_metric_deltas",
            MappingProxyType(aggregate_deltas),
        )

    @property
    def recovered_cases(self) -> int:
        """Number of cases that failed in baseline but succeeded in candidate."""
        return sum(
            item.transition is EvaluationCaseTransition.RECOVERED
            for item in self.case_comparisons
        )

    @property
    def regressed_cases(self) -> int:
        """Number of cases that succeeded in baseline but failed in candidate."""
        return sum(
            item.transition is EvaluationCaseTransition.REGRESSED
            for item in self.case_comparisons
        )

    @property
    def persistent_failure_cases(self) -> int:
        """Number of cases that failed in both runs."""
        return sum(
            item.transition is EvaluationCaseTransition.PERSISTENT_FAILURE
            for item in self.case_comparisons
        )

    @property
    def comparable_successful_cases(self) -> int:
        """Number of cases where retrieval-quality metrics are comparable."""
        return sum(
            item.transition is EvaluationCaseTransition.BOTH_SUCCEEDED
            for item in self.case_comparisons
        )

    @property
    def recovered_case_ids(self) -> tuple[str, ...]:
        """IDs of recovered cases."""
        return tuple(
            item.case_id
            for item in self.case_comparisons
            if item.transition is EvaluationCaseTransition.RECOVERED
        )

    @property
    def regressed_case_ids(self) -> tuple[str, ...]:
        """IDs of regressed cases."""
        return tuple(
            item.case_id
            for item in self.case_comparisons
            if item.transition is EvaluationCaseTransition.REGRESSED
        )

    @property
    def persistent_failure_case_ids(self) -> tuple[str, ...]:
        """IDs of cases that failed in both runs."""
        return tuple(
            item.case_id
            for item in self.case_comparisons
            if item.transition is EvaluationCaseTransition.PERSISTENT_FAILURE
        )

    @property
    def comparable_successful_case_ids(self) -> tuple[str, ...]:
        """IDs of cases with comparable retrieval-quality results."""
        return tuple(
            item.case_id
            for item in self.case_comparisons
            if item.transition is EvaluationCaseTransition.BOTH_SUCCEEDED
        )
