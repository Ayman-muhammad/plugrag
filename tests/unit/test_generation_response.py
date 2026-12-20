"""Tests for normalized generation response domain models."""

from dataclasses import FrozenInstanceError

import pytest

from plugrag.domain.models.generation_response import (
    CompletionStatus,
    GenerationResponse,
    TokenUsage,
)


class TestTokenUsage:
    """Validate optional provider-reported token counts."""

    def test_accepts_both_counts(self) -> None:
        usage = TokenUsage(input_tokens=100, output_tokens=50)

        assert usage.input_tokens == 100
        assert usage.output_tokens == 50

    def test_accepts_missing_usage_values(self) -> None:
        assert TokenUsage() == TokenUsage(
            input_tokens=None,
            output_tokens=None,
        )

    def test_accepts_partial_usage(self) -> None:
        usage = TokenUsage(input_tokens=100)

        assert usage.input_tokens == 100
        assert usage.output_tokens is None

    @pytest.mark.parametrize("value", [0, 1, 100])
    def test_accepts_non_negative_counts(self, value: int) -> None:
        assert TokenUsage(input_tokens=value).input_tokens == value

    @pytest.mark.parametrize("value", [-1, -100])
    def test_rejects_negative_counts(self, value: int) -> None:
        with pytest.raises(ValueError, match="cannot be negative"):
            TokenUsage(input_tokens=value)

    @pytest.mark.parametrize("value", [True, False, 1.5, "100"])
    def test_rejects_invalid_count_types(self, value: object) -> None:
        with pytest.raises(TypeError, match="input_tokens"):
            TokenUsage(input_tokens=value)  # type: ignore[arg-type]

    def test_usage_is_immutable(self) -> None:
        usage = TokenUsage(input_tokens=10, output_tokens=5)

        with pytest.raises(FrozenInstanceError):
            usage.input_tokens = 20  # type: ignore[misc]


class TestGenerationResponse:
    """Validate normalized generation responses."""

    def test_accepts_completed_response(self) -> None:
        response = GenerationResponse(
            text="RAG combines retrieval with generation.",
            model_name="example-model",
            completion_status=CompletionStatus.COMPLETED,
            finish_reason="stop",
            usage=TokenUsage(input_tokens=20, output_tokens=12),
        )

        assert response.completion_status is CompletionStatus.COMPLETED
        assert response.finish_reason == "stop"
        assert response.usage is not None
        assert response.usage.input_tokens == 20

    def test_accepts_incomplete_response_with_partial_text(self) -> None:
        response = GenerationResponse(
            text="RAG combines retrieval",
            model_name="example-model",
            completion_status=CompletionStatus.INCOMPLETE,
            finish_reason="length",
        )

        assert response.text == "RAG combines retrieval"
        assert response.completion_status is CompletionStatus.INCOMPLETE
        assert response.finish_reason == "length"

    def test_accepts_response_without_optional_metadata(self) -> None:
        response = GenerationResponse(
            text="Generated text.",
            model_name="example-model",
            completion_status=CompletionStatus.COMPLETED,
        )

        assert response.finish_reason is None
        assert response.usage is None

    @pytest.mark.parametrize("text", ["", " ", "\t\n"])
    def test_rejects_empty_generated_text(self, text: str) -> None:
        with pytest.raises(ValueError, match="text"):
            GenerationResponse(
                text=text,
                model_name="example-model",
                completion_status=CompletionStatus.COMPLETED,
            )

    @pytest.mark.parametrize("model_name", ["", " ", "\t\n"])
    def test_rejects_empty_model_name(self, model_name: str) -> None:
        with pytest.raises(ValueError, match="model_name"):
            GenerationResponse(
                text="Generated text.",
                model_name=model_name,
                completion_status=CompletionStatus.COMPLETED,
            )

    def test_rejects_invalid_completion_status(self) -> None:
        with pytest.raises(TypeError, match="completion_status"):
            GenerationResponse(
                text="Generated text.",
                model_name="example-model",
                completion_status="completed",  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("reason", ["", " ", "\t\n", 123])
    def test_rejects_invalid_finish_reason(self, reason: object) -> None:
        with pytest.raises(ValueError, match="finish_reason"):
            GenerationResponse(
                text="Generated text.",
                model_name="example-model",
                completion_status=CompletionStatus.COMPLETED,
                finish_reason=reason,  # type: ignore[arg-type]
            )

    def test_rejects_invalid_usage_type(self) -> None:
        with pytest.raises(TypeError, match="usage"):
            GenerationResponse(
                text="Generated text.",
                model_name="example-model",
                completion_status=CompletionStatus.COMPLETED,
                usage={"input_tokens": 10},  # type: ignore[arg-type]
            )

    def test_response_is_immutable(self) -> None:
        response = GenerationResponse(
            text="Generated text.",
            model_name="example-model",
            completion_status=CompletionStatus.COMPLETED,
        )

        with pytest.raises(FrozenInstanceError):
            response.text = "Changed text."  # type: ignore[misc]
