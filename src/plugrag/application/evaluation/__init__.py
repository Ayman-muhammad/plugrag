
"""
Public application API for retrieval evaluation and experiment comparison.

The package exposes application-owned models, contracts, metrics, and
services. Infrastructure implementations remain in their own package.
"""

from plugrag.application.evaluation.comparison_result import (
    EvaluationCaseComparison,
    EvaluationCaseTransition,
    EvaluationComparisonResult,
    RetrievalMetricDelta,
)
from plugrag.application.evaluation.comparison_service import (
    EvaluationComparisonError,
    EvaluationComparisonService,
    EvaluationRunNotFoundError,
)
from plugrag.application.evaluation.evaluation_repository import (
    EvaluationRepository,
)
from plugrag.application.evaluation.evaluation_result import (
    EvaluationCaseResult,
    EvaluationCaseStatus,
    EvaluationDatasetResult,
    RetrievalMetrics,
)
from plugrag.application.evaluation.evaluation_run import EvaluationRun
from plugrag.application.evaluation.evaluation_service import EvaluationService
from plugrag.application.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)

__all__ = [
    "EvaluationCaseComparison",
    "EvaluationCaseResult",
    "EvaluationCaseStatus",
    "EvaluationCaseTransition",
    "EvaluationComparisonError",
    "EvaluationComparisonResult",
    "EvaluationComparisonService",
    "EvaluationDatasetResult",
    "EvaluationRepository",
    "EvaluationRun",
    "EvaluationRunNotFoundError",
    "EvaluationService",
    "RetrievalMetricDelta",
    "RetrievalMetrics",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank_at_k",
]
