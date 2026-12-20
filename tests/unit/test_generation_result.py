"""Tests for application-level generation execution results."""

from dataclasses import FrozenInstanceError

import pytest

from plugrag.application.generation.generation_result import (
    GenerationResult,
    GenerationStatus,
)
from plugrag.domain.models.generation_response import (
    CompletionStatus,
    GenerationResponse,
)


@pytest.fixture
def completed_response() -> GenerationResponse:
    return GenerationResponse(
        text="Generated answer.",
        model_name="example-model",
        completion_status=CompletionStatus.COMPLETED,
    )


@pytest.fixture
def incomplete_response() -> GenerationResponse:
    return GenerationResponse(
        text="Partial generated answer",
        model_name="example-model",
        completion_status=CompletionStatus.INCOMPLETE,
        finish_reason="length",
    )


class TestGenerationResult:
    """Validate application-level generation outcome invariants."""

    def test_accepts_completed_result(
        self,
        completed_response: GenerationResponse,
    ) -> None:
        result = GenerationResult(
            status=GenerationStatus.COMPLETED,
            response=completed_response,
            duration_ms=125.5,
        )

        assert result.status is GenerationStatus.COMPLETED
        assert result.response is completed_response
        assert result.duration_ms == 125.5
        assert result.is_successful is True
        assert result.has_partial_output is False
        assert result.error_type is None
        assert result.error_message is None

    def test_accepts_incomplete_result(
        self,
        incomplete_response: GenerationResponse,
    ) -> None:
        result = GenerationResult(
            status=GenerationStatus.INCOMPLETE,
            response=incomplete_response,
            duration_ms=200,
        )

        assert result.status is GenerationStatus.INCOMPLETE
        assert result.response is incomplete_response
        assert result.is_successful is False
        assert result.has_partial_output is True

    def test_accepts_failed_result(self) -> None:
        result = GenerationResult(
            status=GenerationStatus.FAILED,
            duration_ms=50,
            error_type="ConnectionError",
            error_message="The generation provider is unavailable.",
        )

        assert result.status is GenerationStatus.FAILED
        assert result.response is None
        assert result.is_successful is False
        assert result.has_partial_output is False
        assert result.error_type == "ConnectionError"

    def test_completed_result_requires_response(self) -> None:
        with pytest.raises(ValueError, match="requires a generation response"):
            GenerationResult(
                status=GenerationStatus.COMPLETED,
                duration_ms=10,
            )

    def test_completed_result_rejects_incomplete_response(
        self,
        incomplete_response: GenerationResponse,
    ) -> None:
        with pytest.raises(ValueError, match="completed response"):
            GenerationResult(
                status=GenerationStatus.COMPLETED,
                response=incomplete_response,
                duration_ms=10,
            )

    def test_incomplete_result_requires_response(self) -> None:
        with pytest.raises(ValueError, match="requires a generation response"):
            GenerationResult(
                status=GenerationStatus.INCOMPLETE,
                duration_ms=10,
            )

    def test_incomplete_result_rejects_completed_response(
        self,
        completed_response: GenerationResponse,
    ) -> None:
        with pytest.raises(ValueError, match="incomplete response"):
            GenerationResult(
                status=GenerationStatus.INCOMPLETE,
                response=completed_response,
                duration_ms=10,
            )

    def test_failed_result_rejects_response(
        self,
        completed_response: GenerationResponse,
    ) -> None:
        with pytest.raises(ValueError, match="cannot contain"):
            GenerationResult(
                status=GenerationStatus.FAILED,
                response=completed_response,
                duration_ms=10,
                error_type="RuntimeError",
                error_message="Provider failure.",
            )

    def test_failed_result_requires_error_type(self) -> None:
        with pytest.raises(ValueError, match="requires error_type"):
            GenerationResult(
                status=GenerationStatus.FAILED,
                duration_ms=10,
                error_message="Provider failure.",
            )

    def test_failed_result_requires_error_message(self) -> None:
        with pytest.raises(ValueError, match="requires error_type"):
            GenerationResult(
                status=GenerationStatus.FAILED,
                duration_ms=10,
                error_type="RuntimeError",
            )

    @pytest.mark.parametrize(
        ("error_type", "error_message"),
        [
            ("", "Provider failure."),
            ("RuntimeError", ""),
            (" ", "Provider failure."),
            ("RuntimeError", " "),
        ],
    )
    def test_failed_result_rejects_empty_diagnostics(
        self,
        error_type: str,
        error_message: str,
    ) -> None:
        with pytest.raises(ValueError):
            GenerationResult(
                status=GenerationStatus.FAILED,
                duration_ms=10,
                error_type=error_type,
                error_message=error_message,
            )

    def test_successful_result_rejects_failure_diagnostics(
        self,
        completed_response: GenerationResponse,
    ) -> None:
        with pytest.raises(ValueError, match="failure diagnostics"):
            GenerationResult(
                status=GenerationStatus.COMPLETED,
                response=completed_response,
                duration_ms=10,
                error_type="RuntimeError",
                error_message="Unexpected diagnostic.",
            )

    @pytest.mark.parametrize("duration", [0, 0.1, 100, 250.5])
    def test_accepts_non_negative_duration(self, duration: float) -> None:
        result = GenerationResult(
            status=GenerationStatus.FAILED,
            duration_ms=duration,
            error_type="RuntimeError",
            error_message="Provider failure.",
        )

        assert result.duration_ms == float(duration)

    @pytest.mark.parametrize("duration", [-0.1, -1])
    def test_rejects_negative_duration(self, duration: float) -> None:
        with pytest.raises(ValueError, match="cannot be negative"):
            GenerationResult(
                status=GenerationStatus.FAILED,
                duration_ms=duration,
                error_type="RuntimeError",
                error_message="Provider failure.",
            )

    @pytest.mark.parametrize("duration", [float("nan"), float("inf"), -float("inf")])
    def test_rejects_non_finite_duration(self, duration: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            GenerationResult(
                status=GenerationStatus.FAILED,
                duration_ms=duration,
                error_type="RuntimeError",
                error_message="Provider failure.",
            )

    @pytest.mark.parametrize("duration", [True, "10"])
    def test_rejects_invalid_duration_types(self, duration: object) -> None:
        with pytest.raises(TypeError, match="duration_ms"):
            GenerationResult(
                status=GenerationStatus.FAILED,
                duration_ms=duration,  # type: ignore[arg-type]
                error_type="RuntimeError",
                error_message="Provider failure.",
            )

    def test_rejects_invalid_status_type(self) -> None:
        with pytest.raises(TypeError, match="status"):
            GenerationResult(
                status="completed",  # type: ignore[arg-type]
                duration_ms=10,
            )

    def test_rejects_invalid_response_type(self) -> None:
        with pytest.raises(TypeError, match="GenerationResponse"):
            GenerationResult(
                status=GenerationStatus.COMPLETED,
                response="not a response",  # type: ignore[arg-type]
                duration_ms=10,
            )

    def test_result_is_immutable(
        self,
        completed_response: GenerationResponse,
    ) -> None:
        result = GenerationResult(
            status=GenerationStatus.COMPLETED,
            response=completed_response,
            duration_ms=10,
        )

        with pytest.raises(FrozenInstanceError):
            result.duration_ms = 20  # type: ignore[misc]
