"""
Provider-independent request model for text generation.

The request describes what the application wants a generation provider
to do without exposing any provider-specific configuration or API fields.

Provider-specific model selection and connection settings belong in the
infrastructure adapter, not in this domain model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    """
    Immutable input contract for a text-generation operation.

    Attributes:
        prompt:
            The primary input supplied to the generation model.
        system_instruction:
            Optional instruction describing the model's expected role
            or behaviour.
        temperature:
            Optional sampling temperature in the provider-independent
            range [0.0, 2.0]. None delegates to the provider's configured
            default.
        max_output_tokens:
            Optional upper bound on generated output tokens.
        timeout_seconds:
            Optional maximum duration for the provider operation.

    The request intentionally does not contain a model name. Model
    selection is an infrastructure configuration concern.
    """

    prompt: str
    system_instruction: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        """Validate request values without modifying caller input."""

        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

        if self.system_instruction is not None and (
            not isinstance(self.system_instruction, str)
            or not self.system_instruction.strip()
        ):
            raise ValueError(
                "system_instruction must be None or a non-empty string."
            )

        if self.temperature is not None:
            if (
                isinstance(self.temperature, bool)
                or not isinstance(self.temperature, Real)
            ):
                raise TypeError("temperature must be a real number or None.")

            if not math.isfinite(self.temperature):
                raise ValueError("temperature must be finite.")

            if not 0.0 <= self.temperature <= 2.0:
                raise ValueError("temperature must be between 0.0 and 2.0.")

            object.__setattr__(self, "temperature", float(self.temperature))

        if self.max_output_tokens is not None:
            if (
                isinstance(self.max_output_tokens, bool)
                or not isinstance(self.max_output_tokens, int)
            ):
                raise TypeError("max_output_tokens must be an integer or None.")

            if self.max_output_tokens <= 0:
                raise ValueError("max_output_tokens must be greater than zero.")

        if self.timeout_seconds is not None:
            if (
                isinstance(self.timeout_seconds, bool)
                or not isinstance(self.timeout_seconds, Real)
            ):
                raise TypeError("timeout_seconds must be a real number or None.")

            if not math.isfinite(self.timeout_seconds):
                raise ValueError("timeout_seconds must be finite.")

            if self.timeout_seconds <= 0:
                raise ValueError("timeout_seconds must be greater than zero.")

            object.__setattr__(
                self,
                "timeout_seconds",
                float(self.timeout_seconds),
            )
