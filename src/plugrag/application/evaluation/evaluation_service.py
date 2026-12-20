
"""
Application service for evaluating semantic retrieval quality.

The service executes an EvaluationDataset against an injected retrieval
service, calculates retrieval metrics, measures latency, isolates
individual case failures, and produces an aggregate evaluation report.

Architectural responsibilities:
    - Coordinate retrieval evaluation through the application layer.
    - Keep evaluation orchestration independent of infrastructure adapters.
    - Calculate metrics using pure application-level functions.
    - Isolate individual case failures without aborting an entire dataset.
    - Produce validated, immutable result models.

The service deliberately does not depend on Qdrant, the in-memory vector
store, embedding implementations, or other infrastructure adapters.
"""

from collections.abc import Sequence
from statistics import fmean
from time import perf_counter

from plugrag.application.evaluation.evaluation_result import (
    EvaluationCaseResult,
    EvaluationCaseStatus,
    EvaluationDatasetResult,
    RetrievalMetrics,
)
from plugrag.application.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from plugrag.application.retrieval.vector_store_service import VectorStoreService
from plugrag.domain.models.evaluation_case import EvaluationCase
from plugrag.domain.models.evaluation_dataset import EvaluationDataset


class EvaluationService:
    """
    Execute retrieval benchmarks and produce quality reports.

    Args:
        retrieval_service:
            Application service responsible for embedding queries and
            retrieving ranked vector search results.
        cutoffs:
            Positive, unique retrieval cutoffs used for metric calculation.
            Defaults to (1, 3, 5).

    Each evaluation case is isolated. An ordinary exception during one
    query is recorded in that case's result and does not prevent subsequent
    cases from being evaluated.

    The service uses the retrieval service's public search contract. It
    does not access the underlying vector store or embedder directly.
    """

    def __init__(
        self,
        retrieval_service: VectorStoreService,
        cutoffs: Sequence[int] = (1, 3, 5),
    ) -> None:
        if not isinstance(retrieval_service, VectorStoreService):
            raise TypeError(
                "retrieval_service must be a VectorStoreService instance."
            )

        if not isinstance(cutoffs, (list, tuple)) or not cutoffs:
            raise ValueError("Cutoffs must be a non-empty list or tuple.")

        normalized_cutoffs: list[int] = []

        for cutoff in cutoffs:
            if isinstance(cutoff, bool) or not isinstance(cutoff, int):
                raise TypeError("Every cutoff must be an integer.")

            if cutoff <= 0:
                raise ValueError("Every cutoff must be greater than zero.")

            if cutoff in normalized_cutoffs:
                raise ValueError("Evaluation cutoffs must be unique.")

            normalized_cutoffs.append(cutoff)

        self._retrieval_service = retrieval_service
        self._cutoffs = tuple(sorted(normalized_cutoffs))
        self._retrieval_limit = max(self._cutoffs)

    @property
    def cutoffs(self) -> tuple[int, ...]:
        """Return the configured metric cutoffs."""
        return self._cutoffs

    def evaluate(
        self,
        dataset: EvaluationDataset,
    ) -> EvaluationDatasetResult:
        """
        Evaluate every case in a dataset.

        The retrieval service receives each case's query, filters, and
        minimum-score threshold. Retrieval results are expected to be
        ranked from highest to lowest similarity.

        Quality aggregates use successful cases only. Average latency
        includes every attempted case, including failed evaluations.

        Args:
            dataset:
                Validated evaluation dataset.

        Returns:
            A validated dataset-level report containing individual case
            results and aggregate metrics.

        Raises:
            TypeError:
                If dataset is not an EvaluationDataset.
        """
        if not isinstance(dataset, EvaluationDataset):
            raise TypeError(
                "dataset must be an EvaluationDataset instance."
            )

        # Evaluate cases independently so that one failure cannot prevent
        # the remaining benchmark queries from executing.
        case_results = tuple(
            self._evaluate_case(case)
            for case in dataset.cases
        )

        successful_results = [
            result
            for result in case_results
            if result.status is EvaluationCaseStatus.SUCCESS
        ]

        aggregate_metrics: dict[int, RetrievalMetrics] = {}

        # Failed cases are excluded from quality aggregates. Their failure
        # diagnostics remain available in the individual case results.
        if successful_results:
            for cutoff in self._cutoffs:
                aggregate_metrics[cutoff] = RetrievalMetrics(
                    precision=fmean(
                        result.metrics[cutoff].precision
                        for result in successful_results
                    ),
                    recall=fmean(
                        result.metrics[cutoff].recall
                        for result in successful_results
                    ),
                    reciprocal_rank=fmean(
                        result.metrics[cutoff].reciprocal_rank
                        for result in successful_results
                    ),
                )

        # Latency measures the complete evaluation attempt, not only
        # successful retrievals.
        average_latency_ms = fmean(
            result.latency_ms
            for result in case_results
        )

        return EvaluationDatasetResult(
            dataset_name=dataset.name,
            case_results=case_results,
            cutoffs=self._cutoffs,
            aggregate_metrics=aggregate_metrics,
            average_latency_ms=average_latency_ms,
        )

    def _evaluate_case(
        self,
        case: EvaluationCase,
    ) -> EvaluationCaseResult:
        """
        Evaluate one case while isolating its failures.

        Retrieval, result validation, and metric calculation are performed
        inside the case boundary. An ordinary exception produces a failed
        result with diagnostic information rather than terminating the
        entire dataset evaluation.

        Args:
            case:
                Validated evaluation case.

        Returns:
            A successful or failed evaluation case result.
        """
        started_at = perf_counter()

        try:
            search_results = self._retrieval_service.search(
                query=case.query,
                limit=self._retrieval_limit,
                filters=case.filters,
                min_score=case.min_score,
            )

            if not isinstance(search_results, (list, tuple)):
                raise TypeError(
                    "Retrieval service must return a list or tuple of results."
                )

            retrieved_chunk_ids: list[str] = []

            for index, result in enumerate(search_results):
                chunk_id = getattr(result, "chunk_id", None)

                if not isinstance(chunk_id, str) or not chunk_id.strip():
                    raise ValueError(
                        "Retrieval result at index "
                        f"{index} has an invalid chunk ID."
                    )

                retrieved_chunk_ids.append(chunk_id)

            # The metrics functions independently validate their inputs.
            # All cutoffs operate on the same ranked retrieval response.
            metrics = {
                cutoff: RetrievalMetrics(
                    precision=precision_at_k(
                        retrieved_chunk_ids,
                        case.relevant_chunk_ids,
                        cutoff,
                    ),
                    recall=recall_at_k(
                        retrieved_chunk_ids,
                        case.relevant_chunk_ids,
                        cutoff,
                    ),
                    reciprocal_rank=reciprocal_rank_at_k(
                        retrieved_chunk_ids,
                        case.relevant_chunk_ids,
                        cutoff,
                    ),
                )
                for cutoff in self._cutoffs
            }

            latency_ms = (perf_counter() - started_at) * 1000.0

            return EvaluationCaseResult(
                case_id=case.case_id,
                status=EvaluationCaseStatus.SUCCESS,
                retrieved_chunk_ids=tuple(retrieved_chunk_ids),
                metrics=metrics,
                latency_ms=latency_ms,
            )

        except Exception as error:  # noqa: BLE001
            # Deliberately isolate ordinary per-case failures.
            #
            # KeyboardInterrupt and SystemExit are not caught because they
            # inherit directly from BaseException rather than Exception.
            # This allows process termination and user interrupts to work
            # normally.
            latency_ms = (perf_counter() - started_at) * 1000.0

            return EvaluationCaseResult(
                case_id=case.case_id,
                status=EvaluationCaseStatus.FAILED,
                retrieved_chunk_ids=(),
                metrics={},
                latency_ms=latency_ms,
                error_type=type(error).__name__,
                error_message=str(error) or type(error).__name__,
            )
