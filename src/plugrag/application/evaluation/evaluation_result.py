
"""
Structured results produced by the retrieval evaluation application.

The result models distinguish individual case outcomes from dataset-level
aggregates. Failed cases retain diagnostic information but do not contain
quality metrics, preventing retrieval failures from being mistaken for
valid zero scores.

All collections are defensively normalized and exposed as immutable
structures. Dataset-level validation ensures that case metrics and
aggregate metrics use a consistent set of configured cutoffs.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from math import isclose, isfinite
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    """Quality metrics for one evaluation case at one cutoff."""

    precision: float
    recall: float
    reciprocal_rank: float

    def __post_init__(self) -> None:
        """Ensure all metric values are finite and within [0, 1]."""
        for name, value in (
            ("precision", self.precision),
            ("recall", self.recall),
            ("reciprocal_rank", self.reciprocal_rank),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a numeric value.")

            normalized = float(value)

            if not isfinite(normalized) or not 0.0 <= normalized <= 1.0:
                raise ValueError(f"{name} must be finite and between 0 and 1.")

            object.__setattr__(self, name, normalized)


class EvaluationCaseStatus(Enum):
    """Execution outcome for an individual evaluation case."""

    SUCCESS = "success"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class EvaluationCaseResult:
    """
    Result of evaluating one query against the retrieval system.

    Successful results contain retrieved chunk IDs and metrics for each
    configured cutoff. Failed results contain diagnostic information and
    an empty metrics mapping.
    """

    case_id: str
    status: EvaluationCaseStatus
    retrieved_chunk_ids: tuple[str, ...]
    metrics: Mapping[int, RetrievalMetrics]
    latency_ms: float
    error_type: str | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        """Normalize collections and validate result consistency."""
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("Evaluation result case ID cannot be empty.")

        if not isinstance(self.status, EvaluationCaseStatus):
            raise TypeError("status must be an EvaluationCaseStatus.")

        if not isinstance(self.retrieved_chunk_ids, (list, tuple)):
            raise TypeError("Retrieved chunk IDs must be a list or tuple.")

        if not isinstance(self.metrics, Mapping):
            raise TypeError("Metrics must be a mapping.")

        if isinstance(self.latency_ms, bool) or not isinstance(
            self.latency_ms, (int, float)
        ):
            raise TypeError("Latency must be numeric.")

        latency = float(self.latency_ms)

        if not isfinite(latency) or latency < 0:
            raise ValueError("Latency must be finite and non-negative.")

        normalized_ids: list[str] = []
        seen_ids: set[str] = set()

        for chunk_id in self.retrieved_chunk_ids:
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError("Retrieved chunk IDs must be non-empty strings.")

            normalized_id = chunk_id.strip()

            if normalized_id in seen_ids:
                raise ValueError(
                    f"Duplicate retrieved chunk ID: {normalized_id!r}."
                )

            seen_ids.add(normalized_id)
            normalized_ids.append(normalized_id)

        normalized_metrics: dict[int, RetrievalMetrics] = {}

        for cutoff, metric in self.metrics.items():
            if isinstance(cutoff, bool) or not isinstance(cutoff, int):
                raise TypeError("Metric cutoffs must be integers.")

            if cutoff <= 0:
                raise ValueError("Metric cutoffs must be positive integers.")

            if not isinstance(metric, RetrievalMetrics):
                raise TypeError("Each metric value must be RetrievalMetrics.")

            normalized_metrics[cutoff] = metric

        if self.status is EvaluationCaseStatus.SUCCESS:
            if not normalized_metrics:
                raise ValueError(
                    "Successful results must contain quality metrics."
                )

            if self.error_type is not None or self.error_message is not None:
                raise ValueError(
                    "Successful results cannot contain error details."
                )

        else:
            if normalized_metrics:
                raise ValueError("Failed results cannot contain quality metrics.")

            if not isinstance(self.error_type, str) or not self.error_type.strip():
                raise ValueError("Failed results must contain an error type.")

            if (
                not isinstance(self.error_message, str)
                or not self.error_message.strip()
            ):
                raise ValueError("Failed results must contain an error message.")

        object.__setattr__(self, "case_id", self.case_id.strip())
        object.__setattr__(self, "retrieved_chunk_ids", tuple(normalized_ids))
        object.__setattr__(
            self,
            "metrics",
            MappingProxyType(normalized_metrics),
        )
        object.__setattr__(self, "latency_ms", latency)


@dataclass(frozen=True, slots=True)
class EvaluationDatasetResult:
    """
    Aggregate report for one evaluation dataset.

    Aggregate quality metrics are calculated from successful cases only.
    Average latency includes every attempted case, including failures.

    Every successful case must contain metrics for every configured cutoff.
    Aggregate values must agree with the macro-average of successful cases.
    """

    dataset_name: str
    case_results: tuple[EvaluationCaseResult, ...]
    cutoffs: tuple[int, ...]
    aggregate_metrics: Mapping[int, RetrievalMetrics]
    average_latency_ms: float

    def __post_init__(self) -> None:
        """Normalize and validate the aggregate report."""
        if not isinstance(self.dataset_name, str) or not self.dataset_name.strip():
            raise ValueError("Dataset result name cannot be empty.")

        if not isinstance(self.case_results, (list, tuple)) or not self.case_results:
            raise ValueError("Dataset results must contain at least one case result.")

        if not isinstance(self.cutoffs, (list, tuple)) or not self.cutoffs:
            raise ValueError("Dataset results must contain at least one cutoff.")

        normalized_results = tuple(self.case_results)

        if any(
            not isinstance(result, EvaluationCaseResult)
            for result in normalized_results
        ):
            raise TypeError("Every case result must be an EvaluationCaseResult.")

        case_ids = [result.case_id for result in normalized_results]

        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Dataset result case IDs must be unique.")

        normalized_cutoffs = tuple(self.cutoffs)

        if any(
            isinstance(cutoff, bool)
            or not isinstance(cutoff, int)
            or cutoff <= 0
            for cutoff in normalized_cutoffs
        ):
            raise ValueError("Cutoffs must be positive integers.")

        if len(set(normalized_cutoffs)) != len(normalized_cutoffs):
            raise ValueError("Cutoffs must be unique.")

        if not isinstance(self.aggregate_metrics, Mapping):
            raise TypeError("Aggregate metrics must be a mapping.")

        normalized_aggregates: dict[int, RetrievalMetrics] = {}

        for cutoff, metric in self.aggregate_metrics.items():
            if isinstance(cutoff, bool) or not isinstance(cutoff, int):
                raise TypeError("Aggregate metric cutoffs must be integers.")

            if cutoff not in normalized_cutoffs:
                raise ValueError("Aggregate metric uses an unconfigured cutoff.")

            if not isinstance(metric, RetrievalMetrics):
                raise TypeError("Aggregate values must be RetrievalMetrics.")

            normalized_aggregates[cutoff] = metric

        successful_results = [
            result
            for result in normalized_results
            if result.status is EvaluationCaseStatus.SUCCESS
        ]

        expected_cutoffs = set(normalized_cutoffs)

        for result in successful_results:
            if set(result.metrics) != expected_cutoffs:
                raise ValueError(
                    f"Successful case {result.case_id!r} must contain "
                    "metrics for every configured cutoff."
                )

        if successful_results:
            if set(normalized_aggregates) != expected_cutoffs:
                raise ValueError(
                    "Aggregate metrics must contain every configured cutoff "
                    "when successful cases exist."
                )

            for cutoff in normalized_cutoffs:
                for metric_name in (
                    "precision",
                    "recall",
                    "reciprocal_rank",
                ):
                    expected_value = sum(
                        getattr(result.metrics[cutoff], metric_name)
                        for result in successful_results
                    ) / len(successful_results)

                    actual_value = getattr(
                        normalized_aggregates[cutoff],
                        metric_name,
                    )

                    if not isclose(
                        actual_value,
                        expected_value,
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                    ):
                        raise ValueError(
                            f"Aggregate {metric_name} at cutoff {cutoff} "
                            "does not match the successful-case macro-average."
                        )

        elif normalized_aggregates:
            raise ValueError(
                "Aggregate quality metrics must be empty when all cases fail."
            )

        if isinstance(self.average_latency_ms, bool) or not isinstance(
            self.average_latency_ms, (int, float)
        ):
            raise TypeError("Average latency must be numeric.")

        average_latency = float(self.average_latency_ms)

        if not isfinite(average_latency) or average_latency < 0:
            raise ValueError("Average latency must be finite and non-negative.")

        expected_latency = sum(
            result.latency_ms for result in normalized_results
        ) / len(normalized_results)

        if not isclose(
            average_latency,
            expected_latency,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "Average latency must match the mean latency of all cases."
            )

        object.__setattr__(self, "dataset_name", self.dataset_name.strip())
        object.__setattr__(self, "case_results", normalized_results)
        object.__setattr__(self, "cutoffs", normalized_cutoffs)
        object.__setattr__(
            self,
            "aggregate_metrics",
            MappingProxyType(normalized_aggregates),
        )
        object.__setattr__(self, "average_latency_ms", average_latency)

    @property
    def total_cases(self) -> int:
        """Number of evaluation cases attempted."""
        return len(self.case_results)

    @property
    def successful_cases(self) -> int:
        """Number of cases evaluated successfully."""
        return sum(
            result.status is EvaluationCaseStatus.SUCCESS
            for result in self.case_results
        )

    @property
    def failed_cases(self) -> int:
        """Number of cases that failed during evaluation."""
        return self.total_cases - self.successful_cases

    @property
    def success_rate(self) -> float:
        """Fraction of cases that completed successfully."""
        return self.successful_cases / self.total_cases

    @property
    def is_successful(self) -> bool:
        """Whether every case completed successfully."""
        return self.failed_cases == 0
