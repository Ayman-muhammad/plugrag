"""Configuration for the Ollama generation provider."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from urllib.parse import urlsplit, urlunsplit


@dataclass(frozen=True, slots=True)
class OllamaConfig:
    """Immutable connection and model configuration for Ollama.

    Attributes:
        base_url: Root URL of the Ollama server. The provider appends
            ``/api/generate`` when issuing generation requests.
        model_name: Model identifier understood by the Ollama server.
        timeout_seconds: Default HTTP request timeout. A timeout supplied
            by an individual GenerationRequest takes precedence.
    """

    base_url: str = "http://localhost:11434"
    model_name: str = ""
    timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        """Validate and normalize configuration values."""
        if not isinstance(self.base_url, str):
            raise TypeError("base_url must be a string.")

        if not self.base_url or not self.base_url.strip():
            raise ValueError("base_url must not be empty.")

        if self.base_url != self.base_url.strip():
            raise ValueError("base_url must not contain surrounding whitespace.")

        try:
            parsed_url = urlsplit(self.base_url)
            hostname = parsed_url.hostname
            # Accessing port also validates malformed port declarations.
            _ = parsed_url.port
        except ValueError as exc:
            raise ValueError("base_url must be a valid HTTP or HTTPS URL.") from exc

        if parsed_url.scheme not in {"http", "https"}:
            raise ValueError("base_url must use HTTP or HTTPS.")

        if not parsed_url.netloc or not hostname:
            raise ValueError("base_url must include a hostname.")

        if parsed_url.username is not None or parsed_url.password is not None:
            raise ValueError("base_url must not contain embedded credentials.")

        if parsed_url.query or parsed_url.fragment:
            raise ValueError("base_url must not contain a query or fragment.")

        normalized_url = urlunsplit(
            (
                parsed_url.scheme,
                parsed_url.netloc,
                parsed_url.path.rstrip("/"),
                "",
                "",
            )
        )
        object.__setattr__(self, "base_url", normalized_url)

        if not isinstance(self.model_name, str):
            raise TypeError("model_name must be a string.")

        if not self.model_name or not self.model_name.strip():
            raise ValueError("model_name must not be empty.")

        if self.model_name != self.model_name.strip():
            raise ValueError(
                "model_name must not contain surrounding whitespace."
            )

        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, Real)
        ):
            raise TypeError("timeout_seconds must be a real number.")

        if not math.isfinite(self.timeout_seconds):
            raise ValueError("timeout_seconds must be finite.")

        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")

        object.__setattr__(
            self,
            "timeout_seconds",
            float(self.timeout_seconds),
        )
