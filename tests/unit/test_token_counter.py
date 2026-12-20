"""Unit tests for the application-level token-counting contract."""

from dataclasses import FrozenInstanceError

import pytest

from plugrag.application.context.token_counter import TokenCount


def test_token_count_accepts_valid_exact_measurement() -> None:
    result = TokenCount(
        count=42,
        counter_id="example-tokenizer-v1",
        is_exact=True,
    )

    assert result.count == 42
    assert result.counter_id == "example-tokenizer-v1"
    assert result.is_exact is True


def test_token_count_accepts_valid_estimated_measurement() -> None:
    result = TokenCount(
        count=12,
        counter_id="character-estimator-v1",
        is_exact=False,
    )

    assert result.count == 12
    assert result.is_exact is False


def test_token_count_accepts_zero() -> None:
    result = TokenCount(
        count=0,
        counter_id="example-tokenizer-v1",
        is_exact=True,
    )

    assert result.count == 0


@pytest.mark.parametrize(
    "invalid_count",
    [
        True,
        False,
        1.5,
        "42",
        None,
    ],
)
def test_token_count_rejects_non_integer_counts(
    invalid_count: object,
) -> None:
    with pytest.raises(TypeError, match="non-negative integer"):
        TokenCount(
            count=invalid_count,  # type: ignore[arg-type]
            counter_id="example-tokenizer-v1",
            is_exact=True,
        )


def test_token_count_rejects_negative_count() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        TokenCount(
            count=-1,
            counter_id="example-tokenizer-v1",
            is_exact=True,
        )


@pytest.mark.parametrize(
    "invalid_counter_id",
    [
        "",
        " ",
        "\t",
        None,
        42,
    ],
)
def test_token_count_rejects_invalid_counter_identity(
    invalid_counter_id: object,
) -> None:
    with pytest.raises(ValueError, match="Counter ID"):
        TokenCount(
            count=10,
            counter_id=invalid_counter_id,  # type: ignore[arg-type]
            is_exact=True,
        )


@pytest.mark.parametrize(
    "invalid_exactness",
    [
        1,
        0,
        "true",
        None,
    ],
)
def test_token_count_rejects_non_boolean_exactness(
    invalid_exactness: object,
) -> None:
    with pytest.raises(TypeError, match="exactness"):
        TokenCount(
            count=10,
            counter_id="example-tokenizer-v1",
            is_exact=invalid_exactness,  # type: ignore[arg-type]
        )


def test_token_count_normalizes_counter_id_whitespace() -> None:
    result = TokenCount(
        count=10,
        counter_id="  example-tokenizer-v1  ",
        is_exact=True,
    )

    assert result.counter_id == "example-tokenizer-v1"


def test_token_count_is_immutable() -> None:
    result = TokenCount(
        count=10,
        counter_id="example-tokenizer-v1",
        is_exact=True,
    )

    with pytest.raises(FrozenInstanceError):
        result.count = 20  # type: ignore[misc]


def test_token_count_instances_are_independent() -> None:
    exact = TokenCount(
        count=10,
        counter_id="exact-tokenizer-v1",
        is_exact=True,
    )
    estimated = TokenCount(
        count=10,
        counter_id="estimator-v1",
        is_exact=False,
    )

    assert exact != estimated
    assert exact.is_exact is True
    assert estimated.is_exact is False
