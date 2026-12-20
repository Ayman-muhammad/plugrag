"""Provider-specific exceptions raised by the Ollama adapter."""


class OllamaProviderError(RuntimeError):
    """Base exception for Ollama provider failures."""


class OllamaConnectionError(OllamaProviderError):
    """Raised when the Ollama server cannot be reached."""


class OllamaHTTPError(OllamaProviderError):
    """Raised when Ollama returns an unsuccessful HTTP status."""

    def __init__(self, status_code: int) -> None:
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
