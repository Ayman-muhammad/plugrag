"""Unit tests for the Ollama generation infrastructure adapter."""

from __future__ import annotations

import json
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

from plugrag.domain.models.generation_request import GenerationRequest
from plugrag.domain.models.generation_response import (
    CompletionStatus,
    TokenUsage,
)
from plugrag.infrastructure.llms.ollama_config import OllamaConfig
from plugrag.infrastructure.llms.ollama_errors import (
    OllamaConnectionError,
    OllamaHTTPError,
    OllamaResponseError,
)
from plugrag.infrastructure.llms.ollama_generation_provider import (
    OllamaGenerationProvider,
)


class FakeHTTPResponse:
    """Minimal HTTP response fake for provider tests."""

    def __init__(
        self,
        body: bytes,
        status: int = 200,
    ) -> None:
        self.body = body
        self.status = status
        self.closed = False

    def read(self) -> bytes:
        return self.body

    def close(self) -> None:
        self.closed = True


class RecordingOpener:
    """Record HTTP calls and return a configured response or raise an error."""

    def __init__(
        self,
        response: FakeHTTPResponse | None = None,
        error: Exception | None = None,
    ) -> None:
        self.response = response
        self.error = error
        self.calls: list[tuple[Request, float]] = []

    def __call__(
        self,
        request: Request,
        timeout: float,
    ) -> FakeHTTPResponse:
        self.calls.append((request, timeout))

        if self.error is not None:
            raise self.error

        if self.response is None:
            raise AssertionError("No fake response was configured.")

        return self.response


def make_provider(
    response_payload: dict[str, object] | None = None,
    *,
    response_body: bytes | None = None,
    status: int = 200,
    error: Exception | None = None,
    timeout_seconds: float = 45.0,
) -> tuple[OllamaGenerationProvider, RecordingOpener]:
    """Build a provider and its recording transport."""
    if response_body is None:
        payload = response_payload or {
            "model": "qwen2.5:0.5b",
            "response": "Generated answer.",
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 12,
            "eval_count": 8,
        }
        response_body = json.dumps(payload).encode("utf-8")

    response = FakeHTTPResponse(response_body, status=status)
    opener = RecordingOpener(response=response, error=error)

    provider = OllamaGenerationProvider(
        config=OllamaConfig(
            base_url="http://localhost:11434/",
            model_name="qwen2.5:0.5b",
            timeout_seconds=timeout_seconds,
        ),
        opener=opener,
    )

    return provider, opener


def make_health_provider(
    response_payload: dict[str, object] | None = None,
    *,
    response_body: bytes | None = None,
    status: int = 200,
    error: Exception | None = None,
    timeout_seconds: float = 45.0,
) -> tuple[OllamaGenerationProvider, RecordingOpener]:
    """Build a provider with a configurable Ollama model inventory."""
    if response_body is None:
        payload = (
            response_payload
            if response_payload is not None
            else {
                "models": [
                    {
                        "name": "qwen2.5:0.5b",
                        "model": "qwen2.5:0.5b",
                    }
                ]
            }
        )
        response_body = json.dumps(payload).encode("utf-8")

    response = FakeHTTPResponse(response_body, status=status)
    opener = RecordingOpener(response=response, error=error)

    provider = OllamaGenerationProvider(
        config=OllamaConfig(
            base_url="http://localhost:11434/",
            model_name="qwen2.5:0.5b",
            timeout_seconds=timeout_seconds,
        ),
        opener=opener,
    )

    return provider, opener


# ---------------------------------------------------------------------------
# Generation tests
# ---------------------------------------------------------------------------


def test_generate_maps_request_to_ollama_payload() -> None:
    provider, opener = make_provider()

    request = GenerationRequest(
        prompt="Explain retrieval augmented generation.",
        system_instruction="You are a technical assistant.",
        temperature=0.4,
        max_output_tokens=256,
        timeout_seconds=17.5,
    )

    response = provider.generate(request)

    assert response.text == "Generated answer."
    assert len(opener.calls) == 1

    http_request, timeout = opener.calls[0]

    assert http_request.full_url == (
        "http://localhost:11434/api/generate"
    )
    assert http_request.get_method() == "POST"
    assert http_request.get_header("Content-type") == "application/json"
    assert timeout == 17.5

    payload = json.loads(http_request.data.decode("utf-8"))

    assert payload == {
        "model": "qwen2.5:0.5b",
        "prompt": "Explain retrieval augmented generation.",
        "system": "You are a technical assistant.",
        "stream": False,
        "options": {
            "temperature": 0.4,
            "num_predict": 256,
        },
    }


def test_generate_uses_configured_timeout_when_request_has_none() -> None:
    provider, opener = make_provider(timeout_seconds=90.0)

    provider.generate(GenerationRequest(prompt="Hello"))

    assert opener.calls[0][1] == 90.0


def test_default_opener_passes_timeout_as_keyword() -> None:
    response = FakeHTTPResponse(
        json.dumps(
            {
                "model": "qwen2.5:0.5b",
                "response": "Generated answer.",
                "done": True,
                "done_reason": "stop",
            }
        ).encode("utf-8")
    )

    provider = OllamaGenerationProvider(
        config=OllamaConfig(
            base_url="http://localhost:11434",
            model_name="qwen2.5:0.5b",
            timeout_seconds=45.0,
        )
    )

    with patch(
        "plugrag.infrastructure.llms.ollama_generation_provider.urlopen",
        return_value=response,
    ) as mocked_urlopen:
        provider.generate(
            GenerationRequest(
                prompt="Test prompt",
                timeout_seconds=17.5,
            )
        )

    mocked_urlopen.assert_called_once()
    assert mocked_urlopen.call_args.kwargs == {"timeout": 17.5}
    assert response.closed is True


def test_generate_omits_optional_request_settings() -> None:
    provider, opener = make_provider()

    provider.generate(GenerationRequest(prompt="Hello"))

    payload = json.loads(opener.calls[0][0].data.decode("utf-8"))

    assert payload == {
        "model": "qwen2.5:0.5b",
        "prompt": "Hello",
        "stream": False,
    }


def test_generate_preserves_unicode_in_request_payload() -> None:
    provider, opener = make_provider()

    provider.generate(
        GenerationRequest(prompt="Explain maana ya akili bandia 🧠.")
    )

    payload = json.loads(opener.calls[0][0].data.decode("utf-8"))

    assert payload["prompt"] == "Explain maana ya akili bandia 🧠."


def test_generate_normalizes_completed_response_and_usage() -> None:
    provider, _ = make_provider()

    response = provider.generate(GenerationRequest(prompt="Hello"))

    assert response.text == "Generated answer."
    assert response.model_name == "qwen2.5:0.5b"
    assert response.completion_status is CompletionStatus.COMPLETED
    assert response.finish_reason == "stop"
    assert response.usage == TokenUsage(
        input_tokens=12,
        output_tokens=8,
    )


def test_generate_preserves_incomplete_response() -> None:
    provider, _ = make_provider(
        {
            "model": "qwen2.5:0.5b",
            "response": "Partial answer",
            "done": False,
            "done_reason": "length",
            "prompt_eval_count": 10,
            "eval_count": 20,
        }
    )

    response = provider.generate(GenerationRequest(prompt="Hello"))

    assert response.text == "Partial answer"
    assert response.completion_status is CompletionStatus.INCOMPLETE
    assert response.finish_reason == "length"
    assert response.usage == TokenUsage(
        input_tokens=10,
        output_tokens=20,
    )


def test_generate_preserves_missing_token_usage() -> None:
    provider, _ = make_provider(
        {
            "model": "qwen2.5:0.5b",
            "response": "Answer without usage metadata.",
            "done": True,
        }
    )

    response = provider.generate(GenerationRequest(prompt="Hello"))

    assert response.usage is None
    assert response.finish_reason is None


def test_generate_preserves_partial_token_usage() -> None:
    provider, _ = make_provider(
        {
            "model": "qwen2.5:0.5b",
            "response": "Answer.",
            "done": True,
            "prompt_eval_count": 10,
        }
    )

    response = provider.generate(GenerationRequest(prompt="Hello"))

    assert response.usage == TokenUsage(
        input_tokens=10,
        output_tokens=None,
    )


def test_generate_closes_http_response() -> None:
    provider, opener = make_provider()

    provider.generate(GenerationRequest(prompt="Hello"))

    assert opener.response is not None
    assert opener.response.closed is True


def test_generate_rejects_wrong_request_type() -> None:
    provider, opener = make_provider()

    with pytest.raises(TypeError, match="GenerationRequest"):
        provider.generate("not a request")  # type: ignore[arg-type]

    assert opener.calls == []


def test_generate_maps_http_error() -> None:
    http_error = HTTPError(
        url="http://localhost:11434/api/generate",
        code=503,
        msg="Service unavailable",
        hdrs=None,
        fp=None,
    )
    provider, opener = make_provider(error=http_error)

    with pytest.raises(OllamaHTTPError) as captured:
        provider.generate(GenerationRequest(prompt="Hello"))

    assert captured.value.status_code == 503
    assert len(opener.calls) == 1


@pytest.mark.parametrize(
    "error",
    [
        URLError("Connection refused"),
        TimeoutError("Request timed out"),
        OSError("Network unavailable"),
    ],
)
def test_generate_maps_connection_failures(
    error: Exception,
) -> None:
    provider, opener = make_provider(error=error)

    with pytest.raises(OllamaConnectionError):
        provider.generate(GenerationRequest(prompt="Hello"))

    assert len(opener.calls) == 1


def test_generate_maps_non_success_response_status() -> None:
    provider, opener = make_provider(status=502)

    with pytest.raises(OllamaHTTPError) as captured:
        provider.generate(GenerationRequest(prompt="Hello"))

    assert captured.value.status_code == 502
    assert opener.response is not None
    assert opener.response.closed is True


@pytest.mark.parametrize(
    "response_body",
    [
        b"",
        b"not-json",
        b"\xff\xfe",
        b"[]",
        b"null",
        b'"a JSON string"',
    ],
)
def test_generate_rejects_unreadable_or_non_object_response(
    response_body: bytes,
) -> None:
    provider, _ = make_provider(response_body=response_body)

    with pytest.raises(OllamaResponseError):
        provider.generate(GenerationRequest(prompt="Hello"))


@pytest.mark.parametrize(
    "payload",
    [
        {
            "response": "Answer.",
            "done": True,
        },
        {
            "model": "",
            "response": "Answer.",
            "done": True,
        },
        {
            "model": "qwen2.5:0.5b",
            "response": "",
            "done": True,
        },
        {
            "model": "qwen2.5:0.5b",
            "response": "Answer.",
        },
        {
            "model": "qwen2.5:0.5b",
            "response": "Answer.",
            "done": "true",
        },
        {
            "model": "qwen2.5:0.5b",
            "response": "Answer.",
            "done": True,
            "done_reason": "",
        },
        {
            "model": "qwen2.5:0.5b",
            "response": "Answer.",
            "done": True,
            "prompt_eval_count": -1,
        },
        {
            "model": "qwen2.5:0.5b",
            "response": "Answer.",
            "done": True,
            "eval_count": True,
        },
        {
            "model": "qwen2.5:0.5b",
            "response": "Answer.",
            "done": True,
            "eval_count": 1.5,
        },
    ],
)
def test_generate_rejects_invalid_response_fields(
    payload: dict[str, object],
) -> None:
    provider, _ = make_provider(payload)

    with pytest.raises(OllamaResponseError):
        provider.generate(GenerationRequest(prompt="Hello"))


def test_generate_does_not_retry_failed_requests() -> None:
    provider, opener = make_provider(
        error=URLError("Connection refused")
    )

    with pytest.raises(OllamaConnectionError):
        provider.generate(GenerationRequest(prompt="Hello"))

    assert len(opener.calls) == 1


# ---------------------------------------------------------------------------
# Health-check tests
# ---------------------------------------------------------------------------


def test_health_check_uses_read_only_tags_endpoint() -> None:
    provider, opener = make_health_provider()

    assert provider.health_check() is True

    assert len(opener.calls) == 1

    request, timeout = opener.calls[0]

    assert request.full_url == "http://localhost:11434/api/tags"
    assert request.get_method() == "GET"
    assert request.data is None
    assert timeout == 2.0


def test_health_check_finds_configured_model_by_name() -> None:
    provider, _ = make_health_provider(
        {
            "models": [
                {"name": "another-model:latest"},
                {"name": "qwen2.5:0.5b"},
            ]
        }
    )

    assert provider.health_check() is True


def test_health_check_finds_configured_model_by_model_field() -> None:
    provider, _ = make_health_provider(
        {
            "models": [
                {"model": "qwen2.5:0.5b"},
            ]
        }
    )

    assert provider.health_check() is True


def test_health_check_returns_false_when_model_is_unavailable() -> None:
    provider, _ = make_health_provider(
        {
            "models": [
                {"name": "llama3:latest"},
            ]
        }
    )

    assert provider.health_check() is False


def test_health_check_uses_exact_model_identifier_matching() -> None:
    provider, _ = make_health_provider(
        {
            "models": [
                {"name": "qwen2.5:7b"},
            ]
        }
    )

    assert provider.health_check() is False


def test_health_check_accepts_empty_model_inventory() -> None:
    provider, _ = make_health_provider({"models": []})

    assert provider.health_check() is False


def test_health_check_closes_http_response() -> None:
    provider, opener = make_health_provider()

    provider.health_check()

    assert opener.response is not None
    assert opener.response.closed is True


def test_health_check_maps_http_error() -> None:
    http_error = HTTPError(
        url="http://localhost:11434/api/tags",
        code=503,
        msg="Service unavailable",
        hdrs=None,
        fp=None,
    )
    provider, opener = make_health_provider(error=http_error)

    with pytest.raises(OllamaHTTPError) as captured:
        provider.health_check()

    assert captured.value.status_code == 503
    assert len(opener.calls) == 1


@pytest.mark.parametrize(
    "error",
    [
        URLError("Connection refused"),
        TimeoutError("Request timed out"),
        OSError("Network unavailable"),
    ],
)
def test_health_check_maps_connection_failures(
    error: Exception,
) -> None:
    provider, opener = make_health_provider(error=error)

    with pytest.raises(OllamaConnectionError):
        provider.health_check()

    assert len(opener.calls) == 1


@pytest.mark.parametrize(
    "response_body",
    [
        b"",
        b"not-json",
        b"\xff\xfe",
        b"[]",
        b"null",
        b'"a JSON string"',
        b"{}",
        b'{"models": null}',
        b'{"models": {}}',
        b'{"models": ["qwen2.5:0.5b"]}',
        b'{"models": [{}]}',
        b'{"models": [{"name": ""}]}',
        b'{"models": [{"name": 123}]}',
    ],
)
def test_health_check_rejects_invalid_model_inventory(
    response_body: bytes,
) -> None:
    provider, _ = make_health_provider(response_body=response_body)

    with pytest.raises(OllamaResponseError):
        provider.health_check()


def test_health_check_rejects_non_success_response_status() -> None:
    provider, opener = make_health_provider(status=502)

    with pytest.raises(OllamaHTTPError) as captured:
        provider.health_check()

    assert captured.value.status_code == 502
    assert opener.response is not None
    assert opener.response.closed is True


def test_health_check_does_not_use_generation_timeout() -> None:
    provider, opener = make_health_provider(timeout_seconds=120.0)

    provider.health_check()

    assert opener.calls[0][1] == 2.0