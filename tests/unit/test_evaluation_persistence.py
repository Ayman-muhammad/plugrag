
"""Tests for evaluation-service persistence orchestration."""

from types import SimpleNamespace

import pytest

from plugrag.application.evaluation import (
    EvaluationCaseStatus,
    EvaluationRun,
    EvaluationService,
)
from plugrag.application.retrieval.vector_store_service import VectorStoreService
from plugrag.domain.models.evaluation_case import EvaluationCase
from plugrag.domain.models.evaluation_dataset import EvaluationDataset


class FakeEmbedder:
    """Provide deterministic embeddings for retrieval-service tests."""

    def embed(self, texts):
        return [[0.1, 0.2] for _ in texts]


class FakeVectorStore:
    """Provide deterministic retrieval results."""

    def __init__(self, responses):
        self.responses = list(responses)

    def search(self, query_vector, limit, filters=None, min_score=None):
        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        return response


class FakeEvaluationRepository:
    """Capture saved runs and simulate persistence failures."""

    def __init__(self, save_error=None):
        self.saved_runs = []
        self.save_error = save_error

    def save(self, run):
        if self.save_error is not None:
            raise self.save_error

        self.saved_runs.append(run)

    def get(self, run_id):
        return next(
            (run for run in self.saved_runs if run.run_id == run_id),
            None,
        )

    def list_runs(self):
        return tuple(self.saved_runs)

    def delete(self, run_id):
        for index, run in enumerate(self.saved_runs):
            if run.run_id == run_id:
                del self.saved_runs[index]
                return True

        return False


def make_retrieval_service(responses):
    """Build the real retrieval application service with fake adapters."""
    return VectorStoreService(
        vector_store=FakeVectorStore(responses),
        embedder=FakeEmbedder(),
        model_name="test-embedding-model",
    )


def make_dataset():
    """Build a minimal valid evaluation dataset."""
    return EvaluationDataset(
        name="Persistence integration benchmark",
        description="Tests evaluation persistence orchestration.",
        cases=[
            EvaluationCase(
                case_id="case-001",
                query="What is retrieval augmented generation?",
                relevant_chunk_ids=("chunk-001",),
            ),
        ],
    )


def make_retrieval_response():
    """Return one relevant retrieval result."""
    return [SimpleNamespace(chunk_id="chunk-001")]


def test_evaluate_and_save_persists_and_returns_evaluation_run():
    repository = FakeEvaluationRepository()
    service = EvaluationService(
        retrieval_service=make_retrieval_service(
            [make_retrieval_response()]
        ),
        cutoffs=(1, 3),
        evaluation_repository=repository,
    )

    configuration = {
        "embedding_model": "test-embedding-model",
        "vector_store": "in-memory",
        "retrieval": {
            "limit": 3,
            "minimum_score": 0.65,
        },
    }

    run = service.evaluate_and_save(
        make_dataset(),
        configuration=configuration,
    )

    assert isinstance(run, EvaluationRun)
    assert run.run_id
    assert run.created_at.tzinfo is not None
    assert run.result.dataset_name == "Persistence integration benchmark"
    assert run.result.successful_cases == 1
    assert run.result.failed_cases == 0
    assert run.result.case_results[0].status is EvaluationCaseStatus.SUCCESS

    assert run.configuration["embedding_model"] == "test-embedding-model"
    assert run.configuration["retrieval"]["limit"] == 3

    assert repository.saved_runs == [run]
    assert repository.get(run.run_id) == run
    assert repository.list_runs() == (run,)


def test_evaluate_remains_available_without_repository():
    service = EvaluationService(
        retrieval_service=make_retrieval_service(
            [make_retrieval_response()]
        ),
        cutoffs=(1,),
    )

    result = service.evaluate(make_dataset())

    assert result.dataset_name == "Persistence integration benchmark"
    assert result.successful_cases == 1


def test_evaluate_and_save_requires_repository():
    service = EvaluationService(
        retrieval_service=make_retrieval_service(
            [make_retrieval_response()]
        ),
        cutoffs=(1,),
    )

    with pytest.raises(RuntimeError, match="injected EvaluationRepository"):
        service.evaluate_and_save(make_dataset())


def test_evaluate_and_save_rejects_invalid_configuration_before_retrieval():
    service = EvaluationService(
        retrieval_service=make_retrieval_service([]),
        cutoffs=(1,),
        evaluation_repository=FakeEvaluationRepository(),
    )

    with pytest.raises(TypeError, match="configuration must be a mapping"):
        service.evaluate_and_save(
            make_dataset(),
            configuration=["invalid"],
        )


def test_evaluate_and_save_propagates_repository_failure():
    repository = FakeEvaluationRepository(
        save_error=OSError("Simulated persistence failure")
    )

    service = EvaluationService(
        retrieval_service=make_retrieval_service(
            [make_retrieval_response()]
        ),
        cutoffs=(1,),
        evaluation_repository=repository,
    )

    with pytest.raises(OSError, match="Simulated persistence failure"):
        service.evaluate_and_save(make_dataset())

    assert repository.saved_runs == []


def test_evaluate_and_save_persists_runs_with_failed_cases():
    repository = FakeEvaluationRepository()

    service = EvaluationService(
        retrieval_service=make_retrieval_service(
            [RuntimeError("Simulated retrieval failure")]
        ),
        cutoffs=(1,),
        evaluation_repository=repository,
    )

    run = service.evaluate_and_save(make_dataset())

    assert run.result.failed_cases == 1
    assert run.result.successful_cases == 0
    assert run.result.aggregate_metrics == {}
    assert run.result.case_results[0].error_type == "RuntimeError"
    assert repository.saved_runs == [run]


def test_evaluation_service_rejects_invalid_repository_dependency():
    with pytest.raises(TypeError, match="EvaluationRepository contract"):
        EvaluationService(
            retrieval_service=make_retrieval_service([]),
            evaluation_repository=object(),
        )
