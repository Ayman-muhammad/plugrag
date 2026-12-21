"""Provider-specific exceptions raised by the Ollama adapter.

These exceptions preserve Ollama-specific failure information while
participating in PlugRAG's shared operational exception hierarchy.

The application layer can catch PlugRAGOperationalError without
depending on Ollama-specific infrastructure types.
"""

from plugrag.domain.exceptions import PlugRAGOperationalError


class OllamaProviderError(PlugRAGOperationalError):
    """Base exception for recognized Ollama provider failures."""


class OllamaConnectionError(OllamaProviderError):
    """Raised when the Ollama server cannot be reached."""


class OllamaHTTPError(OllamaProviderError):
    """Raised when Ollama returns an unsuccessful HTTP status."""

    def __init__(self, status_code: int) -> None:
        """Initialize an HTTP failure with its validated status code."""
        if isinstance(status_code, bool) or not isinstance(status_code, int):
            raise TypeError("status_code must be an integer.")

        if status_code < 100 or status_code > 599:
            raise ValueError("status_code must be a valid HTTP status code.")

        self.status_code = status_code

        super().__init__(
            f"Ollama returned an unsuccessful HTTP status: {status_code}."
        )


class OllamaResponseError(OllamaProviderError):
    """Raised when Ollama returns an unreadable or malformed response."""