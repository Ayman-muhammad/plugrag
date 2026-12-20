
"""
Application service for evaluating semantic retrieval quality.

The service executes an EvaluationDataset against an injected retrieval
service, calculates retrieval metrics, measures latency, isolates
individual case failures, and produces aggregate evaluation reports.

An optional application-owned EvaluationRepository enables benchmark
runs to be persisted without coupling evaluation orchestration to a
specific storage technology.

Architectural responsibilities:
    - Coordinate retrieval evaluation through the application layer.
    - Keep evaluation orchestration independent of infrastructure adapters.
    - Calculate metrics using pure application-level functions.
    - Isolate individual case failures without aborting a dataset.
    - Produce validated, immutable result models.
    - Optionally persist complete, reproducible evaluation runs.

The service deliberately does not depend on Qdrant, the in-memory vector
store, embedding implementations, JSON, or filesystem layout.
"""

from collections.abc import Mapping, Sequence
from statistics import fmean
from time import perf_counter
from typing import Any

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
    Execute retrieval benchmarks and optionally persist their results.

    Args:
        retrieval_service:
            Application service responsible for embedding queries and
            retrieving ranked vector search results.
        cutoffs:
            Positive, unique retrieval cutoffs used for metric calculation.
            Defaults to (1, 3, 5).
        evaluation_repository:
            Optional application-owned persistence port. When provided,
            it enables evaluate_and_save().

    Quality aggregates use successful cases only. Average latency includes
    every attempted case, including failed evaluations.
    """

    def __init__(
        self,
        retrieval_service: VectorStoreService,
        cutoffs: Sequence[int] = (1, 3, 5),
        evaluation_repository: EvaluationRepository | None = None,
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

        # Validate the injected persistence port structurally. This keeps
        # the application layer independent of concrete infrastructure
        # repository implementations.
        if evaluation_repository is not None:
            required_methods = ("save", "get", "list_runs", "delete")

            if any(
                not callable(getattr(evaluation_repository, method, None))
                for method in required_methods
            ):
                raise TypeError(
                    "evaluation_repository must implement the "
                    "EvaluationRepository contract."
                )

        self._retrieval_service = retrieval_service
        self._evaluation_repository = evaluation_repository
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
        Evaluate every case in a dataset without persisting the result.

        This method preserves the original evaluation behaviour and
        remains usable whether or not a repository was injected.
        """
        if not isinstance(dataset, EvaluationDataset):
            raise TypeError(
                "dataset must be an EvaluationDataset instance."
            )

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

        # Failed cases are excluded from quality aggregates.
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

        # Latency includes all attempted cases, including failures.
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

    def evaluate_and_save(
        self,
        dataset: EvaluationDataset,
        configuration: Mapping[str, Any] | None = None,
    ) -> EvaluationRun:
        """
        Execute a benchmark and persist its complete evaluation run.

        The caller supplies configuration metadata explicitly. The service
        does not inspect private retrieval-service or infrastructure state
        to guess which model, vector store, or retrieval settings were used.

        Args:
            dataset:
                Validated evaluation dataset.
            configuration:
                Optional JSON-compatible configuration metadata describing
                the benchmark execution.

        Returns:
            The EvaluationRun successfully submitted to the repository.

        Raises:
            RuntimeError:
                If no evaluation repository was injected.
            TypeError:
                If the dataset or configuration has an invalid type, or
                configuration contains unsupported Python value types.
            ValueError:
                If configuration contains invalid values, such as
                non-finite floating-point numbers or invalid strings.
            EvaluationRepositoryError:
                Not raised or wrapped here; repository exceptions propagate
                unchanged from the injected repository.

        Notes:
            Exceptions raised by the injected repository propagate
            unchanged. A benchmark must not be reported as successfully
            persisted when storage fails.

            Retrieval evaluation is completed before the run is saved.
            Consequently, invalid nested configuration values are detected
            when EvaluationRun validates the completed result.
        """
        if self._evaluation_repository is None:
            raise RuntimeError(
                "evaluate_and_save requires an injected "
                "EvaluationRepository."
            )

        if not isinstance(dataset, EvaluationDataset):
            raise TypeError(
                "dataset must be an EvaluationDataset instance."
            )

        if configuration is None:
            normalized_configuration: Mapping[str, Any] = {}
        elif isinstance(configuration, Mapping):
            normalized_configuration = configuration
        else:
            raise TypeError("configuration must be a mapping or None.")

        result = self.evaluate(dataset)

        run = EvaluationRun(
            result=result,
            configuration=normalized_configuration,
        )

        # Do not suppress repository exceptions. The caller must know
        # whether the completed run was successfully persisted.
        self._evaluation_repository.save(run)

        return run

    def _evaluate_case(
        self,
        case: EvaluationCase,
    ) -> EvaluationCaseResult:
        """
        Evaluate one case while isolating its failures.

        Ordinary retrieval, result-validation, and metric-calculation
        exceptions are recorded against the affected case. Process-level
        interrupts and termination signals are not swallowed.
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
            # Isolate ordinary per-case failures. KeyboardInterrupt and
            # SystemExit inherit from BaseException and remain uncaught.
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
