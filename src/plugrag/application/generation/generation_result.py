"""
Immutable application-level result for a generation operation.

The domain response describes normalized provider output. This
application model describes the outcome of attempting the operation,
including execution duration and failure diagnostics.

A failed generation has no response. An incomplete generation retains
its response so callers can inspect and potentially report partial text.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from numbers import Real

from plugrag.domain.models.generation_response import (
    CompletionStatus,
    GenerationResponse,
)


class GenerationStatus(str, Enum):
    """Application-level outcome of a generation attempt."""

    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """
    Immutable outcome of one application-level generation attempt.

    Invariants:

    - COMPLETED requires a completed GenerationResponse.
    - INCOMPLETE requires an incomplete GenerationResponse.
    - FAILED requires error diagnostics and must not contain a response.
    - Failed results retain duration and error information.
    - Partial provider output is retained for incomplete results.
    """

    status: GenerationStatus
    duration_ms: float
    response: GenerationResponse | None = None
    error_type: str | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        """Enforce consistent execution-result states."""

        if not isinstance(self.status, GenerationStatus):
            raise TypeError("status must be a GenerationStatus value.")

        if isinstance(self.duration_ms, bool) or not isinstance(
            self.duration_ms, Real
        ):
            raise TypeError("duration_ms must be a real number.")

        if not math.isfinite(self.duration_ms):
            raise ValueError("duration_ms must be finite.")

        if self.duration_ms < 0:
            raise ValueError("duration_ms cannot be negative.")

        object.__setattr__(self, "duration_ms", float(self.duration_ms))

        if self.response is not None and not isinstance(
            self.response, GenerationResponse
        ):
            raise TypeError(
                "response must be a GenerationResponse instance or None."
            )

        if self.error_type is not None and (
            not isinstance(self.error_type, str)
            or not self.error_type.strip()
        ):
            raise ValueError(
                "error_type must be None or a non-empty string."
            )

        if self.error_message is not None and (
            not isinstance(self.error_message, str)
            or not self.error_message.strip()
        ):
            raise ValueError(
                "error_message must be None or a non-empty string."
            )

        if self.status is GenerationStatus.COMPLETED:
            if self.response is None:
                raise ValueError(
                    "A completed result requires a generation response."
                )

            if (
                self.response.completion_status
                is not CompletionStatus.COMPLETED
            ):
                raise ValueError(
                    "A completed result requires a completed response."
                )

            self._validate_no_error_diagnostics()

        elif self.status is GenerationStatus.INCOMPLETE:
            if self.response is None:
                raise ValueError(
                    "An incomplete result requires a generation response."
                )

            if (
                self.response.completion_status
                is not CompletionStatus.INCOMPLETE
            ):
                raise ValueError(
                    "An incomplete result requires an incomplete response."
                )

            self._validate_no_error_diagnostics()

        elif self.status is GenerationStatus.FAILED:
            if self.response is not None:
                raise ValueError(
                    "A failed result cannot contain a generation response."
                )

            if self.error_type is None or self.error_message is None:
                raise ValueError(
                    "A failed result requires error_type and error_message."
                )

    def _validate_no_error_diagnostics(self) -> None:
        """Prevent successful outcomes from carrying failure diagnostics."""

        if self.error_type is not None or self.error_message is not None:
            raise ValueError(
                "Successful and incomplete results cannot contain "
                "failure diagnostics."
            )

    @property
    def is_successful(self) -> bool:
        """
        Return whether generation completed normally.

        Incomplete output is deliberately not considered successful.
        """

        return self.status is GenerationStatus.COMPLETED

    @property
    def has_partial_output(self) -> bool:
        """Return whether an incomplete response is available."""

        return self.status is GenerationStatus.INCOMPLETE
