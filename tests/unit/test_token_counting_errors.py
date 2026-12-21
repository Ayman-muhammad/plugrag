"""Tests for application-level token-counting exceptions."""

import pytest

from plugrag.application.context import TokenCountingError
from plugrag.domain.exceptions import PlugRAGOperationalError


def test_token_counting_error_inherits_shared_operational_error() -> None:
    error = TokenCountingError("Tokenizer operation failed.")

    assert isinstance(error, TokenCountingError)
    assert isinstance(error, PlugRAGOperationalError)
    assert isinstance(error, RuntimeError)


def test_token_counting_error_preserves_message() -> None:
    message = "The tokenizer could not complete the counting operation."

    error = TokenCountingError(message)

    assert str(error) == message


def test_token_counting_error_preserves_original_cause() -> None:
    original_error = OSError("Tokenizer resource unavailable.")

    with pytest.raises(TokenCountingError) as captured:
        try:
            raise original_error
        except OSError as exc:
            raise TokenCountingError(
                "Token counting could not be completed."
            ) from exc

    assert captured.value.__cause__ is original_error


def test_token_counting_error_can_be_caught_by_shared_base() -> None:
    with pytest.raises(PlugRAGOperationalError):
        raise TokenCountingError("Tokenizer operation failed.")
