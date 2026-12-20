
"""Tests for the JSON-backed evaluation repository."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from plugrag.application.evaluation.evaluation_result import (
    EvaluationCaseResult,
    EvaluationCaseStatus,
    EvaluationDatasetResult,
    RetrievalMetrics,
)
from plugrag.application.evaluation.evaluation_run import EvaluationRun
from plugrag.infrastructure.evaluation.json_evaluation_repository import (
    EvaluationRepositoryError,
    EvaluationRunAlreadyExistsError,
    EvaluationRunSerializationError,
    JsonEvaluationRepository,
)


@pytest.fixture
def successful_metrics() -> RetrievalMetrics:
    """Provide representative retrieval metrics."""
    return RetrievalMetrics(
        precision=0.75,
        recall=0.50,
        reciprocal_rank=1.0,
    )


@pytest.fixture
def evaluation_run(successful_metrics: RetrievalMetrics) -> EvaluationRun:
    """Build a representative run containing successful and failed cases."""
    successful_case = EvaluationCaseResult(
        case_id="case-001",
        status=EvaluationCaseStatus.SUCCESS,
        retrieved_chunk_ids=("chunk-001", "chunk-002"),
        metrics={
            1: successful_metrics,
            3: RetrievalMetrics(
                precision=0.50,
                recall=0.75,
                reciprocal_rank=1.0,
            ),
        },
        latency_ms=12.5,
    )

    failed_case = EvaluationCaseResult(
        case_id="case-002",
        status=EvaluationCaseStatus.FAILED,
        retrieved_chunk_ids=(),
        metrics={},
        latency_ms=27.5,
        error_type="ConnectionError",
        error_message="Vector store connection was unavailable.",
    )

    result = EvaluationDatasetResult(
        dataset_name="retrieval-quality-v1",
        case_results=(successful_case, failed_case),
        cutoffs=(1, 3),
        aggregate_metrics={
            1: successful_metrics,
            3: RetrievalMetrics(
                precision=0.50,
                recall=0.75,
                reciprocal_rank=1.0,
            ),
        },
        average_latency_ms=20.0,
    )

    return EvaluationRun(
        result=result,
        run_id="benchmark-run-001",
        created_at=datetime(2026, 12, 20, 9, 30, tzinfo=UTC),
        configuration={
            "embedding_model": "local-test-embedder",
            "vector_store": "qdrant",
            "retrieval": {
                "limit": 10,
                "minimum_score": 0.65,
            },
            "chunking": {
                "strategy": "recursive",
                "chunk_size": 500,
                "overlap": 50,
            },
            "tags": ["baseline", "regression"],
        },
    )


@pytest.fixture
def repository(tmp_path: Path) -> JsonEvaluationRepository:
    """Create a repository backed by an isolated temporary directory."""
    return JsonEvaluationRepository(tmp_path / "evaluations")


def test_repository_creates_storage_directory(tmp_path: Path) -> None:
    """The configured storage directory should be created automatically."""
    directory = tmp_path / "nested" / "evaluations"

    repository = JsonEvaluationRepository(directory)

    assert directory.is_dir()
    assert repository.directory == directory


def test_repository_rejects_invalid_directory_argument() -> None:
    """Invalid directory arguments should fail early."""
    with pytest.raises(TypeError):
        JsonEvaluationRepository(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        JsonEvaluationRepository("   ")


def test_repository_rejects_path_that_is_a_file(tmp_path: Path) -> None:
    """A regular file cannot be used as the repository directory."""
    file_path = tmp_path / "not-a-directory"
    file_path.write_text("existing file", encoding="utf-8")

    with pytest.raises(EvaluationRepositoryError):
        JsonEvaluationRepository(file_path)


def test_save_and_get_preserve_complete_evaluation_run(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Saving and retrieving should preserve every run field."""
    repository.save(evaluation_run)

    restored = repository.get(evaluation_run.run_id)

    assert restored == evaluation_run
    assert restored is not None
    assert restored.run_id == evaluation_run.run_id
    assert restored.created_at == evaluation_run.created_at
    assert dict(restored.configuration) == dict(evaluation_run.configuration)
    assert restored.result.dataset_name == "retrieval-quality-v1"
    assert restored.result.total_cases == 2
    assert restored.result.successful_cases == 1
    assert restored.result.failed_cases == 1

    failed_case = restored.result.case_results[1]

    assert failed_case.status is EvaluationCaseStatus.FAILED
    assert failed_case.error_type == "ConnectionError"
    assert failed_case.error_message == (
        "Vector store connection was unavailable."
    )


def test_save_creates_one_json_file_per_run(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Each run should be persisted as an independent JSON document."""
    repository.save(evaluation_run)

    records = list(repository.directory.glob("run_*.json"))

    assert len(records) == 1

    payload = json.loads(records[0].read_text(encoding="utf-8"))

    assert payload["schema_version"] == 1
    assert payload["run_id"] == evaluation_run.run_id
    assert payload["result"]["dataset_name"] == "retrieval-quality-v1"


def test_saved_json_contains_failed_case_diagnostics(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Failed-case diagnostic information must survive serialization."""
    repository.save(evaluation_run)

    record = next(repository.directory.glob("run_*.json"))
    payload = json.loads(record.read_text(encoding="utf-8"))

    failed_case = payload["result"]["case_results"][1]

    assert failed_case["status"] == "failed"
    assert failed_case["error_type"] == "ConnectionError"
    assert failed_case["error_message"] == (
        "Vector store connection was unavailable."
    )
    assert failed_case["metrics"] == {}


def test_save_preserves_nested_configuration(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Nested immutable configuration should become valid JSON structures."""
    repository.save(evaluation_run)

    restored = repository.get(evaluation_run.run_id)

    assert restored is not None
    assert restored.configuration["retrieval"]["limit"] == 10
    assert restored.configuration["chunking"]["overlap"] == 50
    assert restored.configuration["tags"] == ("baseline", "regression")


def test_save_rejects_duplicate_run_id(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Saving an existing run ID must never silently overwrite it."""
    repository.save(evaluation_run)

    replacement = EvaluationRun(
        result=evaluation_run.result,
        run_id=evaluation_run.run_id,
        created_at=datetime(2026, 12, 21, tzinfo=UTC),
        configuration={"replacement": True},
    )

    with pytest.raises(EvaluationRunAlreadyExistsError):
        repository.save(replacement)

    restored = repository.get(evaluation_run.run_id)

    assert restored == evaluation_run
    assert restored is not None
    assert "replacement" not in restored.configuration


def test_save_rejects_non_evaluation_run(
    repository: JsonEvaluationRepository,
) -> None:
    """The repository should enforce its application contract."""
    with pytest.raises(TypeError):
        repository.save(object())  # type: ignore[arg-type]


def test_get_returns_none_for_missing_run(
    repository: JsonEvaluationRepository,
) -> None:
    """A missing run should not be treated as a persistence failure."""
    assert repository.get("missing-run") is None


def test_list_runs_returns_deterministic_timestamp_order(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Runs should be ordered by timestamp and then run ID."""
    later_run = EvaluationRun(
        result=evaluation_run.result,
        run_id="run-later",
        created_at=datetime(2026, 12, 22, tzinfo=UTC),
    )

    earlier_run = EvaluationRun(
        result=evaluation_run.result,
        run_id="run-earlier",
        created_at=datetime(2026, 12, 19, tzinfo=UTC),
    )

    repository.save(later_run)
    repository.save(evaluation_run)
    repository.save(earlier_run)

    runs = repository.list_runs()

    assert tuple(run.run_id for run in runs) == (
        "run-earlier",
        "benchmark-run-001",
        "run-later",
    )


def test_list_runs_returns_empty_tuple_for_empty_repository(
    repository: JsonEvaluationRepository,
) -> None:
    """An empty repository should return an immutable empty tuple."""
    assert repository.list_runs() == ()


def test_list_runs_uses_run_id_as_tie_breaker(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Equal timestamps should produce stable run-ID ordering."""
    timestamp = evaluation_run.created_at

    run_b = EvaluationRun(
        result=evaluation_run.result,
        run_id="run-b",
        created_at=timestamp,
    )

    run_a = EvaluationRun(
        result=evaluation_run.result,
        run_id="run-a",
        created_at=timestamp,
    )

    repository.save(run_b)
    repository.save(run_a)

    assert [run.run_id for run in repository.list_runs()] == [
        "run-a",
        "run-b",
    ]


def test_delete_removes_existing_run(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Deleting an existing record should return True."""
    repository.save(evaluation_run)

    assert repository.delete(evaluation_run.run_id) is True
    assert repository.get(evaluation_run.run_id) is None


def test_delete_returns_false_for_missing_run(
    repository: JsonEvaluationRepository,
) -> None:
    """Deleting a nonexistent record should return False."""
    assert repository.delete("missing-run") is False


def test_run_id_cannot_escape_repository_directory(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Path-like run IDs must not influence the destination directory."""
    unsafe_id = "../outside/benchmark"

    unsafe_run = EvaluationRun(
        result=evaluation_run.result,
        run_id=unsafe_id,
        created_at=evaluation_run.created_at,
    )

    repository.save(unsafe_run)

    restored = repository.get(unsafe_id)

    assert restored == unsafe_run
    assert len(list(repository.directory.glob("run_*.json"))) == 1
    assert not (repository.directory.parent / "outside").exists()


def test_run_id_with_unicode_round_trips(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Unicode run IDs should be preserved by reversible filename encoding."""
    unicode_run = EvaluationRun(
        result=evaluation_run.result,
        run_id="benchmark-اختبار-東京",
        created_at=evaluation_run.created_at,
    )

    repository.save(unicode_run)

    assert repository.get(unicode_run.run_id) == unicode_run


def test_unsupported_schema_version_is_rejected(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """The repository must not silently interpret unknown schema versions."""
    repository.save(evaluation_run)

    record = next(repository.directory.glob("run_*.json"))
    payload = json.loads(record.read_text(encoding="utf-8"))
    payload["schema_version"] = 999
    record.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(
        EvaluationRunSerializationError,
        match="Unsupported evaluation record schema version",
    ):
        repository.get(evaluation_run.run_id)


def test_corrupted_json_is_rejected(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Malformed JSON should produce an explicit serialization error."""
    repository.save(evaluation_run)

    record = next(repository.directory.glob("run_*.json"))
    record.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(
        EvaluationRunSerializationError,
        match="not valid JSON",
    ):
        repository.get(evaluation_run.run_id)


def test_duplicate_json_keys_are_rejected(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Duplicate JSON keys must not be silently accepted."""
    repository.save(evaluation_run)

    record = next(repository.directory.glob("run_*.json"))
    record.write_text(
        '{"schema_version": 1, "schema_version": 1}',
        encoding="utf-8",
    )

    with pytest.raises(
        EvaluationRunSerializationError,
        match="duplicate key",
    ):
        repository.get(evaluation_run.run_id)


def test_unknown_record_fields_are_rejected(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Unexpected top-level fields should fail strict schema validation."""
    repository.save(evaluation_run)

    record = next(repository.directory.glob("run_*.json"))
    payload = json.loads(record.read_text(encoding="utf-8"))
    payload["unexpected"] = "not supported"
    record.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(
        EvaluationRunSerializationError,
        match="unexpected fields",
    ):
        repository.get(evaluation_run.run_id)


def test_malformed_record_is_rejected_during_listing(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Listing must not silently hide a corrupted persisted record."""
    repository.save(evaluation_run)

    record = next(repository.directory.glob("run_*.json"))
    record.write_text("not-json", encoding="utf-8")

    with pytest.raises(EvaluationRunSerializationError):
        repository.list_runs()


def test_save_cleans_temporary_file_when_publication_fails(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Failed publication should not leave temporary files behind."""
    with patch(
        "plugrag.infrastructure.evaluation.json_evaluation_repository.os.link",
        side_effect=OSError("Simulated filesystem failure"),
    ), pytest.raises(EvaluationRepositoryError):
        repository.save(evaluation_run)

    assert list(repository.directory.glob(".evaluation-*.tmp")) == []
    assert list(repository.directory.glob("run_*.json")) == []


def test_save_uses_create_only_publication(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """The repository should publish the completed temporary file by linking."""
    with patch(
        "plugrag.infrastructure.evaluation.json_evaluation_repository.os.link",
        wraps=os.link,
    ) as link_mock:
        repository.save(evaluation_run)

    link_mock.assert_called_once()
    assert repository.get(evaluation_run.run_id) == evaluation_run


def test_repository_rejects_noncanonical_metric_cutoff(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Noncanonical JSON metric keys must not be silently normalized."""
    repository.save(evaluation_run)

    record = next(repository.directory.glob("run_*.json"))
    payload = json.loads(record.read_text(encoding="utf-8"))

    metrics = payload["result"]["case_results"][0]["metrics"]
    metrics["01"] = metrics.pop("1")

    record.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvaluationRunSerializationError):
        repository.get(evaluation_run.run_id)


def test_run_timestamp_is_normalized_to_utc(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Persisted timestamps should reconstruct as timezone-aware UTC."""
    utc_plus_three = timezone(timedelta(hours=3))

    non_utc_run = EvaluationRun(
        result=evaluation_run.result,
        run_id="timezone-run",
        created_at=datetime(
            2026,
            12,
            20,
            12,
            30,
            tzinfo=utc_plus_three,
        ),
    )

    repository.save(non_utc_run)

    restored = repository.get(non_utc_run.run_id)

    assert restored is not None
    assert restored.created_at.tzinfo is UTC
    assert restored.created_at == non_utc_run.created_at


@pytest.mark.parametrize(
    ("invalid_run_id", "expected_exception"),
    [
        ("\ud800", ValueError),
        ("run\nid", ValueError),
        ("", ValueError),
        ("   ", ValueError),
        (None, TypeError),
        (123, TypeError),
    ],
)
def test_get_rejects_invalid_run_ids(
    repository: JsonEvaluationRepository,
    invalid_run_id: object,
    expected_exception: type[Exception],
) -> None:
    """Lookup must reject malformed IDs before filesystem access."""
    with pytest.raises(expected_exception):
        repository.get(invalid_run_id)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("invalid_run_id", "expected_exception"),
    [
        ("\ud800", ValueError),
        ("run\nid", ValueError),
        ("", ValueError),
        ("   ", ValueError),
        (None, TypeError),
        (123, TypeError),
    ],
)
def test_delete_rejects_invalid_run_ids(
    repository: JsonEvaluationRepository,
    invalid_run_id: object,
    expected_exception: type[Exception],
) -> None:
    """Deletion must reject malformed IDs before filesystem access."""
    with pytest.raises(expected_exception):
        repository.delete(invalid_run_id)  # type: ignore[arg-type]


def test_get_normalizes_surrounding_run_id_whitespace(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Lookup should use the normalized ID consistently."""
    repository.save(evaluation_run)

    restored = repository.get(f"  {evaluation_run.run_id}  ")

    assert restored == evaluation_run


def test_delete_normalizes_surrounding_run_id_whitespace(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Deletion should use the same normalized ID as lookup."""
    repository.save(evaluation_run)

    assert repository.delete(f"  {evaluation_run.run_id}  ") is True
    assert repository.get(evaluation_run.run_id) is None


@pytest.mark.parametrize(
    "invalid_field",
    [
        "dataset_name",
        "case_id",
        "retrieved_chunk_id",
        "error_type",
        "error_message",
    ],
)
def test_save_rejects_invalid_unicode_in_result_strings(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
    invalid_field: str,
) -> None:
    """
    Serialization must reject surrogate code points in result strings.

    The result models currently validate string types and non-empty values,
    but Unicode scalar validation belongs at this UTF-8 persistence boundary.
    """
    invalid_text = "invalid-\ud800-value"
    original_result = evaluation_run.result

    successful_case, failed_case = original_result.case_results

    if invalid_field == "dataset_name":
        invalid_result = replace(
            original_result,
            dataset_name=invalid_text,
        )

    elif invalid_field == "case_id":
        invalid_case = replace(
            successful_case,
            case_id=invalid_text,
        )
        invalid_result = replace(
            original_result,
            case_results=(invalid_case, failed_case),
        )

    elif invalid_field == "retrieved_chunk_id":
        invalid_case = replace(
            successful_case,
            retrieved_chunk_ids=(invalid_text, "chunk-002"),
        )
        invalid_result = replace(
            original_result,
            case_results=(invalid_case, failed_case),
        )

    elif invalid_field == "error_type":
        invalid_case = replace(
            failed_case,
            error_type=invalid_text,
        )
        invalid_result = replace(
            original_result,
            case_results=(successful_case, invalid_case),
        )

    else:
        invalid_case = replace(
            failed_case,
            error_message=invalid_text,
        )
        invalid_result = replace(
            original_result,
            case_results=(successful_case, invalid_case),
        )

    invalid_run = replace(
        evaluation_run,
        result=invalid_result,
    )

    with pytest.raises(
        EvaluationRunSerializationError,
        match="invalid Unicode surrogate",
    ):
        repository.save(invalid_run)

    # Validation must happen before temporary-file creation or publication.
    assert list(repository.directory.glob(".evaluation-*.tmp")) == []
    assert list(repository.directory.glob("run_*.json")) == []


def test_save_preserves_valid_supplementary_unicode_in_result_strings(
    repository: JsonEvaluationRepository,
    evaluation_run: EvaluationRun,
) -> None:
    """Valid supplementary Unicode characters must remain serializable."""
    successful_case, failed_case = evaluation_run.result.case_results

    unicode_case = replace(
        successful_case,
        retrieved_chunk_ids=("chunk-😀", "chunk-002"),
    )

    unicode_result = replace(
        evaluation_run.result,
        dataset_name="retrieval-quality-東京-😀",
        case_results=(unicode_case, failed_case),
    )

    unicode_run = replace(
        evaluation_run,
        result=unicode_result,
    )

    repository.save(unicode_run)

    restored = repository.get(unicode_run.run_id)

    assert restored == unicode_run
    assert restored is not None
    assert restored.result.dataset_name == "retrieval-quality-東京-😀"
    assert restored.result.case_results[0].retrieved_chunk_ids[0] == "chunk-😀"
