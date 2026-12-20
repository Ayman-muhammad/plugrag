"""
Provider-independent response models for text generation.

These models represent normalized output from any supported generation
provider. They deliberately exclude provider-specific response objects,
HTTP metadata and raw API payloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CompletionStatus(str, Enum):
    """
    Normalized completion state reported by a generation provider.

    COMPLETED:
        The provider indicates that generation finished normally.

    INCOMPLETE:
        The provider indicates that generation stopped before normal
        completion, for example because an output limit was reached.
    """

    COMPLETED = "completed"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """
    Optional token-consumption information reported by a provider.

    Either count may be unavailable. None means that the provider did
    not supply that measurement; it must not be interpreted as zero.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None

    def __post_init__(self) -> None:
        """Validate token counts while preserving unavailable values."""

        for field_name in ("input_tokens", "output_tokens"):
            value = getattr(self, field_name)

            if value is None:
                continue

            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer or None.")

            if value < 0:
                raise ValueError(f"{field_name} cannot be negative.")


@dataclass(frozen=True, slots=True)
class GenerationResponse:
    """
    Normalized output returned by a generation provider.

    Attributes:
        text:
            Generated text. Partial text is valid when completion_status
            is INCOMPLETE.
        model_name:
            The actual model identifier reported by the provider.
        completion_status:
            Whether generation completed normally or stopped early.
        finish_reason:
            Optional normalized explanation of why generation stopped.
        usage:
            Optional token usage supplied by the provider.
    """

    text: str
    model_name: str
    completion_status: CompletionStatus
    finish_reason: str | None = None
    usage: TokenUsage | None = None

    def __post_init__(self) -> None:
        """Validate normalized response data."""

        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("text must be a non-empty string.")

        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if not isinstance(self.completion_status, CompletionStatus):
            raise TypeError(
                "completion_status must be a CompletionStatus value."
            )

        if self.finish_reason is not None and (
            not isinstance(self.finish_reason, str)
            or not self.finish_reason.strip()
        ):
            raise ValueError(
                "finish_reason must be None or a non-empty string."
            )

        if self.usage is not None and not isinstance(self.usage, TokenUsage):
            raise TypeError("usage must be a TokenUsage instance or None.")
