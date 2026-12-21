
"""Tests for Ollama's integration with PlugRAG operational exceptions."""

import pytest

from plugrag.domain.exceptions import PlugRAGOperationalError
from plugrag.infrastructure.llms.ollama_errors import (
    OllamaConnectionError,
    OllamaHTTPError,
    OllamaProviderError,
    OllamaResponseError,
)


def test_ollama_provider_error_inherits_shared_operational_error() -> None:
    error = OllamaProviderError("Ollama failure")

    assert isinstance(error, RuntimeError)
    assert isinstance(error, PlugRAGOperationalError)


@pytest.mark.parametrize(
    "exception_type",
    [
        OllamaConnectionError,
        OllamaHTTPError,
        OllamaResponseError,
    ],
)
def test_ollama_specific_errors_inherit_shared_operational_error(
    exception_type: type[OllamaProviderError],
) -> None:
    if exception_type is OllamaHTTPError:
        error = exception_type(503)
    else:
        error = exception_type("Ollama operation failed")

    assert isinstance(error, OllamaProviderError)
    assert isinstance(error, PlugRAGOperationalError)


@pytest.mark.parametrize(
    "status_code",
    [100, 200, 301, 404, 500, 599],
)
def test_http_error_preserves_valid_status_code(status_code: int) -> None:
    error = OllamaHTTPError(status_code)

    assert error.status_code == status_code
    assert isinstance(error, PlugRAGOperationalError)


@pytest.mark.parametrize(
    "status_code",
    [True, False, 200.0, "503", None],
)
def test_http_error_rejects_non_integer_status_codes(
    status_code: object,
) -> None:
    with pytest.raises(TypeError, match="status_code"):
        OllamaHTTPError(status_code)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "status_code",
    [99, 600, -1, 0],
)
def test_http_error_rejects_out_of_range_status_codes(
    status_code: int,
) -> None:
    with pytest.raises(ValueError, match="valid HTTP status"):
        OllamaHTTPError(status_code)
