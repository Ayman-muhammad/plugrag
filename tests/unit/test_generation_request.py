"""Tests for the immutable GenerationRequest domain model."""

from dataclasses import FrozenInstanceError

import pytest

from plugrag.domain.models.generation_request import GenerationRequest


class TestGenerationRequest:
    """Validate request construction and immutability."""

    def test_accepts_minimal_request(self) -> None:
        request = GenerationRequest(prompt="Explain retrieval-augmented generation.")

        assert request.prompt == "Explain retrieval-augmented generation."
        assert request.system_instruction is None
        assert request.temperature is None
        assert request.max_output_tokens is None
        assert request.timeout_seconds is None

    def test_accepts_all_supported_options(self) -> None:
        request = GenerationRequest(
            prompt="Explain RAG.",
            system_instruction="Be concise.",
            temperature=0.7,
            max_output_tokens=512,
            timeout_seconds=30,
        )

        assert request.system_instruction == "Be concise."
        assert request.temperature == 0.7
        assert request.max_output_tokens == 512
        assert request.timeout_seconds == 30.0

    @pytest.mark.parametrize("prompt", ["", " ", "\t\n"])
    def test_rejects_empty_prompt(self, prompt: str) -> None:
        with pytest.raises(ValueError, match="prompt"):
            GenerationRequest(prompt=prompt)

    @pytest.mark.parametrize("instruction", ["", " ", "\t\n", 123])
    def test_rejects_invalid_system_instruction(self, instruction: object) -> None:
        with pytest.raises(ValueError, match="system_instruction"):
            GenerationRequest(
                prompt="Valid prompt.",
                system_instruction=instruction,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("temperature", [0.0, 0.5, 1, 2.0])
    def test_accepts_temperature_within_supported_range(
        self,
        temperature: float,
    ) -> None:
        request = GenerationRequest(
            prompt="Valid prompt.",
            temperature=temperature,
        )

        assert request.temperature == float(temperature)

    @pytest.mark.parametrize("temperature", [-0.01, 2.01])
    def test_rejects_temperature_outside_supported_range(
        self,
        temperature: float,
    ) -> None:
        with pytest.raises(ValueError, match="temperature"):
            GenerationRequest(prompt="Valid prompt.", temperature=temperature)

    @pytest.mark.parametrize("temperature", [float("nan"), float("inf"), -float("inf")])
    def test_rejects_non_finite_temperature(self, temperature: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            GenerationRequest(prompt="Valid prompt.", temperature=temperature)

    @pytest.mark.parametrize("temperature", [True, False, "0.7"])
    def test_rejects_invalid_temperature_types(
        self,
        temperature: object,
    ) -> None:
        with pytest.raises(TypeError, match="temperature"):
            GenerationRequest(
                prompt="Valid prompt.",
                temperature=temperature,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("token_limit", [1, 128, 4096])
    def test_accepts_positive_output_token_limit(self, token_limit: int) -> None:
        request = GenerationRequest(
            prompt="Valid prompt.",
            max_output_tokens=token_limit,
        )

        assert request.max_output_tokens == token_limit

    @pytest.mark.parametrize("token_limit", [0, -1])
    def test_rejects_non_positive_output_token_limit(
        self,
        token_limit: int,
    ) -> None:
        with pytest.raises(ValueError, match="greater than zero"):
            GenerationRequest(
                prompt="Valid prompt.",
                max_output_tokens=token_limit,
            )

    @pytest.mark.parametrize("token_limit", [True, 1.5, "100"])
    def test_rejects_invalid_output_token_limit_types(
        self,
        token_limit: object,
    ) -> None:
        with pytest.raises(TypeError, match="max_output_tokens"):
            GenerationRequest(
                prompt="Valid prompt.",
                max_output_tokens=token_limit,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("timeout", [0.001, 1, 30.5])
    def test_accepts_positive_timeout(self, timeout: float) -> None:
        request = GenerationRequest(
            prompt="Valid prompt.",
            timeout_seconds=timeout,
        )

        assert request.timeout_seconds == float(timeout)

    @pytest.mark.parametrize("timeout", [0, -1, -0.1])
    def test_rejects_non_positive_timeout(self, timeout: float) -> None:
        with pytest.raises(ValueError, match="greater than zero"):
            GenerationRequest(
                prompt="Valid prompt.",
                timeout_seconds=timeout,
            )

    @pytest.mark.parametrize("timeout", [float("nan"), float("inf"), -float("inf")])
    def test_rejects_non_finite_timeout(self, timeout: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            GenerationRequest(
                prompt="Valid prompt.",
                timeout_seconds=timeout,
            )

    @pytest.mark.parametrize("timeout", [True, "30"])
    def test_rejects_invalid_timeout_types(self, timeout: object) -> None:
        with pytest.raises(TypeError, match="timeout_seconds"):
            GenerationRequest(
                prompt="Valid prompt.",
                timeout_seconds=timeout,  # type: ignore[arg-type]
            )

    def test_request_is_immutable(self) -> None:
        request = GenerationRequest(prompt="Valid prompt.")

        with pytest.raises(FrozenInstanceError):
            request.prompt = "Changed prompt."  # type: ignore[misc]
