
"""Unit tests for the EvaluationRun application model."""

from datetime import UTC, datetime, timedelta, timezone

import pytest

from plugrag.application.evaluation.evaluation_result import (
    EvaluationCaseResult,
    EvaluationCaseStatus,
    EvaluationDatasetResult,
    RetrievalMetrics,
)
from plugrag.application.evaluation.evaluation_run import EvaluationRun


@pytest.fixture
def evaluation_result() -> EvaluationDatasetResult:
    """Build a valid minimal evaluation result."""

    metrics = RetrievalMetrics(
        precision=1.0,
        recall=1.0,
        reciprocal_rank=1.0,
    )

    case_result = EvaluationCaseResult(
        case_id="case-001",
        status=EvaluationCaseStatus.SUCCESS,
        retrieved_chunk_ids=("chunk-001",),
        metrics={1: metrics},
        latency_ms=12.5,
    )

    return EvaluationDatasetResult(
        dataset_name="sample-benchmark",
        case_results=(case_result,),
        cutoffs=(1,),
        aggregate_metrics={1: metrics},
        average_latency_ms=12.5,
    )


@pytest.fixture
def invalid_unicode_surrogates() -> tuple[str, str]:
    """Provide distinct invalid Unicode surrogate code points."""

    return (
        chr(0xD800),
        chr(0xDFFF),
    )


def test_evaluation_run_generates_unique_ids(
    evaluation_result: EvaluationDatasetResult,
) -> None:
    """Each automatically generated run ID should be unique."""

    first = EvaluationRun(result=evaluation_result)
    second = EvaluationRun(result=evaluation_result)

    assert first.run_id
    assert second.run_id
    assert first.run_id != second.run_id


def test_evaluation_run_defaults_to_utc(
    evaluation_result: EvaluationDatasetResult,
) -> None:
    """Generated timestamps should use UTC."""

    run = EvaluationRun(result=evaluation_result)

    assert run.created_at.tzinfo is UTC


def test_evaluation_run_normalizes_timestamp_to_utc(
    evaluation_result: EvaluationDatasetResult,
) -> None:
    """Timestamps supplied in other timezones should normalize to UTC."""

    original = datetime(
        2026,
        12,
        20,
        12,
        0,
        tzinfo=timezone(timedelta(hours=3)),
    )

    run = EvaluationRun(
        result=evaluation_result,
        created_at=original,
    )

    assert run.created_at == datetime(
        2026,
        12,
        20,
        9,
        0,
        tzinfo=UTC,
    )


def test_evaluation_run_rejects_naive_timestamp(
    evaluation_result: EvaluationDatasetResult,
) -> None:
    """Naive timestamps must not introduce timezone ambiguity."""

    with pytest.raises(ValueError, match="timezone"):
        EvaluationRun(
            result=evaluation_result,
            created_at=datetime(2026, 12, 20, 12, 0),
        )


def test_evaluation_run_rejects_invalid_result() -> None:
    """The result must use the application evaluation result model."""

    with pytest.raises(TypeError, match="EvaluationDatasetResult"):
        EvaluationRun(result="not-a-result")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "run_id",
    ["", "   ", "\ninvalid", "invalid\n"],
)
def test_evaluation_run_rejects_invalid_run_id(
    evaluation_result: EvaluationDatasetResult,
    run_id: str,
) -> None:
    """Empty identifiers and control characters must be rejected."""

    with pytest.raises(ValueError):
        EvaluationRun(
            result=evaluation_result,
            run_id=run_id,
        )


@pytest.mark.parametrize("surrogate_index", [0, 1])
def test_evaluation_run_rejects_invalid_unicode_in_run_id(
    evaluation_result: EvaluationDatasetResult,
    invalid_unicode_surrogates: tuple[str, str],
    surrogate_index: int,
) -> None:
    """Run IDs must contain valid Unicode scalar values."""

    surrogate = invalid_unicode_surrogates[surrogate_index]

    with pytest.raises(ValueError, match="Unicode surrogate"):
        EvaluationRun(
            result=evaluation_result,
            run_id=f"benchmark-{surrogate}",
        )


def test_evaluation_run_trims_run_id(
    evaluation_result: EvaluationDatasetResult,
) -> None:
    """Surrounding ordinary whitespace should be normalized."""

    run = EvaluationRun(
        result=evaluation_result,
        run_id="  benchmark-001  ",
    )

    assert run.run_id == "benchmark-001"


def test_evaluation_run_accepts_valid_supplementary_unicode(
    evaluation_result: EvaluationDatasetResult,
) -> None:
    """Valid supplementary Unicode characters must remain supported."""

    run = EvaluationRun(
        result=evaluation_result,
        run_id="benchmark-🚀",
        configuration={
            "description": "Retrieval benchmark 🚀",
            "labels": ["production", "实验"],
        },
    )

    assert run.run_id == "benchmark-🚀"
    assert run.configuration["description"] == "Retrieval benchmark 🚀"
    assert run.configuration["labels"] == ("production", "实验")


def test_configuration_is_immutable(
    evaluation_result: EvaluationDatasetResult,
) -> None:
    """Nested configuration must not retain mutable caller references."""

    original = {
        "embedding_model": "example-model",
        "retrieval": {
            "limit": 10,
            "filters": ["published", "approved"],
        },
    }

    run = EvaluationRun(
        result=evaluation_result,
        configuration=original,
    )

    original["embedding_model"] = "changed-model"
    original["retrieval"]["filters"].append("changed")

    assert run.configuration["embedding_model"] == "example-model"
    assert run.configuration["retrieval"]["filters"] == (
        "published",
        "approved",
    )

    with pytest.raises(TypeError):
        run.configuration["new_key"] = "value"  # type: ignore[index]

    with pytest.raises(TypeError):
        run.configuration["retrieval"]["limit"] = 20  # type: ignore[index]


@pytest.mark.parametrize(
    "configuration",
    [
        {"invalid": object()},
        {"invalid": float("nan")},
        {"invalid": float("inf")},
        {1: "invalid-key"},
    ],
)
def test_evaluation_run_rejects_non_json_configuration(
    evaluation_result: EvaluationDatasetResult,
    configuration: dict,
) -> None:
    """Unsupported configuration values must be rejected."""

    with pytest.raises((TypeError, ValueError)):
        EvaluationRun(
            result=evaluation_result,
            configuration=configuration,
        )


@pytest.mark.parametrize(
    "configuration_case",
    [
        0,
        1,
        2,
        3,
        4,
    ],
)
def test_evaluation_run_rejects_invalid_unicode_in_configuration(
    evaluation_result: EvaluationDatasetResult,
    invalid_unicode_surrogates: tuple[str, str],
    configuration_case: int,
) -> None:
    """Invalid Unicode must be rejected at every configuration depth."""

    first_surrogate, second_surrogate = invalid_unicode_surrogates

    configurations = (
        {"invalid": first_surrogate},
        {"invalid": second_surrogate},
        {first_surrogate: "invalid-key"},
        {"nested": {"invalid": second_surrogate}},
        {"nested": ["valid", {"invalid": first_surrogate}]},
    )

    with pytest.raises(ValueError, match="Unicode surrogate"):
        EvaluationRun(
            result=evaluation_result,
            configuration=configurations[configuration_case],
        )


def test_evaluation_run_rejects_non_mapping_configuration(
    evaluation_result: EvaluationDatasetResult,
) -> None:
    """The top-level configuration must be a mapping."""

    with pytest.raises(TypeError, match="mapping"):
        EvaluationRun(
            result=evaluation_result,
            configuration=[],
        )  # type: ignore[arg-type]
