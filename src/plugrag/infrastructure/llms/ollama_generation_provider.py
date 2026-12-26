"""
Ollama implementation of the provider-independent generation contract.

This adapter translates PlugRAG generation requests into Ollama's
non-streaming ``/api/generate`` HTTP API and normalizes the response
into domain-owned models.

It also provides a lightweight, read-only health check against
Ollama's ``/api/tags`` endpoint.

Architectural boundaries:
    - Domain models remain provider-independent.
    - Ollama configuration and HTTP transport remain in infrastructure.
    - No third-party HTTP or Ollama SDK is required.
    - The HTTP opener is injectable so unit tests never require a
      running Ollama server.
    - No automatic retries are performed.

The adapter deliberately preserves incomplete generations and optional
token usage instead of inventing successful completion or zero usage.
"""

from __future__ import annotations

import json
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from plugrag.domain.interfaces.generation_provider import GenerationProvider
from plugrag.domain.models.generation_request import GenerationRequest
from plugrag.domain.models.generation_response import (
    CompletionStatus,
    GenerationResponse,
    TokenUsage,
)
from plugrag.infrastructure.llms.ollama_config import OllamaConfig
from plugrag.infrastructure.llms.ollama_errors import (
    OllamaConnectionError,
    OllamaHTTPError,
    OllamaResponseError,
)

# Health checks must remain fast even when generation requests have
# deliberately long inference timeouts.
_HEALTH_CHECK_TIMEOUT_SECONDS = 2.0


class _HTTPResponse(Protocol):
    """Minimal response interface required from the HTTP opener."""

    def read(self) -> bytes:
        """Read the complete response body."""

    def close(self) -> None:
        """Release the underlying response resources."""


class _HTTPOpener(Protocol):
    """Callable interface for the injectable HTTP transport."""

    def __call__(
        self,
        request: Request,
        timeout: float,
    ) -> _HTTPResponse:
        """Execute an HTTP request and return its response."""


def _default_http_opener(
    request: Request,
    timeout: float,
) -> _HTTPResponse:
    """
    Execute a request using urllib with an explicit timeout keyword.

    urllib.request.urlopen accepts the timeout as a keyword argument.
    Passing it positionally would bind it to the request body parameter.
    """
    return urlopen(request, timeout=timeout)


class OllamaGenerationProvider(GenerationProvider):
    """
    Generate text through an Ollama server.

    Args:
        config:
            Immutable Ollama endpoint, model and default-timeout settings.
        opener:
            Optional HTTP opener. Defaults to urllib.request.urlopen.
            Inject a compatible callable in tests to avoid network access.

    Request mapping:
        GenerationRequest.prompt
            -> Ollama ``prompt``

        GenerationRequest.system_instruction
            -> Ollama ``system``

        GenerationRequest.temperature
            -> Ollama ``options.temperature``

        GenerationRequest.max_output_tokens
            -> Ollama ``options.num_predict``

        GenerationRequest.timeout_seconds
            -> HTTP request timeout, overriding the configured default.

    Response mapping:
        Ollama ``response``
            -> GenerationResponse.text

        Ollama ``model``
            -> GenerationResponse.model_name

        Ollama ``done``
            -> GenerationResponse.completion_status

        Ollama ``done_reason``
            -> GenerationResponse.finish_reason

        Ollama ``prompt_eval_count`` and ``eval_count``
            -> TokenUsage.input_tokens and TokenUsage.output_tokens
    """

    def __init__(
        self,
        config: OllamaConfig,
        opener: _HTTPOpener | None = None,
    ) -> None:
        if not isinstance(config, OllamaConfig):
            raise TypeError("config must be an OllamaConfig instance.")

        self._config = config
        self._opener = (
            opener if opener is not None else _default_http_opener
        )

    def health_check(self) -> bool:
        """
        Check whether Ollama is reachable and the configured model exists.

        This operation is read-only. It queries ``/api/tags`` and never
        triggers model loading or text generation.

        Returns:
            True:
                The server responded successfully and the exact configured
                model identifier was found.
            False:
                The server responded successfully, but the configured
                model was not present in its model inventory.

        Raises:
            OllamaConnectionError:
                If the server cannot be reached or the request times out.
            OllamaHTTPError:
                If the server returns an unsuccessful HTTP status.
            OllamaResponseError:
                If the response is not valid JSON or violates the expected
                model-inventory response structure.
        """
        http_request = Request(
            url=f"{self._config.base_url}/api/tags",
            method="GET",
        )

        response_body = self._execute_request(
            http_request,
            _HEALTH_CHECK_TIMEOUT_SECONDS,
        )

        return self._parse_health_response(response_body)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """
        Execute one non-streaming generation request.

        Raises:
            TypeError:
                If request is not a GenerationRequest.
            OllamaConnectionError:
                If the server cannot be reached or the connection fails.
            OllamaHTTPError:
                If the server returns an unsuccessful HTTP status.
            OllamaResponseError:
                If the response cannot be decoded or violates the
                expected Ollama response contract.
        """
        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest instance.")

        payload = self._build_payload(request)
        request_body = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

        http_request = Request(
            url=f"{self._config.base_url}/api/generate",
            data=request_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        timeout = (
            request.timeout_seconds
            if request.timeout_seconds is not None
            else self._config.timeout_seconds
        )

        response_body = self._execute_request(
            http_request,
            timeout,
        )

        return self._parse_response(response_body)

    def _build_payload(self, request: GenerationRequest) -> dict[str, object]:
        """Translate a domain request into an Ollama request payload."""
        payload: dict[str, object] = {
            "model": self._config.model_name,
            "prompt": request.prompt,
            "stream": False,
        }

        if request.system_instruction is not None:
            payload["system"] = request.system_instruction

        options: dict[str, int | float] = {}

        if request.temperature is not None:
            options["temperature"] = request.temperature

        if request.max_output_tokens is not None:
            options["num_predict"] = request.max_output_tokens

        if options:
            payload["options"] = options

        return payload

    def _execute_request(
        self,
        request: Request,
        timeout: float,
    ) -> bytes:
        """
        Execute the HTTP request and return its raw response body.

        HTTPError is handled before URLError because HTTPError is a
        subclass of URLError. The response is always closed after use.
        """
        try:
            response = self._opener(request, timeout)

        except HTTPError as exc:
            raise OllamaHTTPError(exc.code) from exc

        except (URLError, TimeoutError, OSError) as exc:
            raise OllamaConnectionError(
                "Could not communicate with the Ollama server."
            ) from exc

        try:
            status_code = getattr(response, "status", None)

            if status_code is not None and (
                isinstance(status_code, bool)
                or not isinstance(status_code, int)
            ):
                raise OllamaResponseError(
                    "Ollama returned an invalid HTTP status value."
                )

            if status_code is not None and not 200 <= status_code < 300:
                raise OllamaHTTPError(status_code)

            body = response.read()

        except OllamaHTTPError:
            raise

        except OllamaResponseError:
            raise

        except (TimeoutError, OSError) as exc:
            raise OllamaConnectionError(
                "The Ollama response could not be read."
            ) from exc

        finally:
            try:
                response.close()
            except OSError:
                # A close failure must not hide the primary request result
                # or the original transport/response exception.
                pass

        if not isinstance(body, bytes):
            raise OllamaResponseError(
                "Ollama returned a response body that was not bytes."
            )

        if not body:
            raise OllamaResponseError("Ollama returned an empty response body.")

        return body

    def _parse_health_response(self, response_body: bytes) -> bool:
        """
        Validate the Ollama model inventory and locate the configured model.

        Ollama model entries commonly expose both ``name`` and ``model``.
        Either field may identify the configured model. Comparison is
        deliberately exact to avoid reporting a different model tag as
        available.
        """
        try:
            decoded_body = response_body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise OllamaResponseError(
                "Ollama returned a model inventory that was not valid UTF-8."
            ) from exc

        try:
            payload = json.loads(decoded_body)
        except json.JSONDecodeError as exc:
            raise OllamaResponseError(
                "Ollama returned malformed model inventory JSON."
            ) from exc

        if not isinstance(payload, dict):
            raise OllamaResponseError(
                "Ollama model inventory must be a JSON object."
            )

        models = payload.get("models")

        if not isinstance(models, list):
            raise OllamaResponseError(
                "Ollama model inventory must contain a models list."
            )

        for model_entry in models:
            if not isinstance(model_entry, dict):
                raise OllamaResponseError(
                    "Ollama model inventory contains an invalid model entry."
                )

            identifiers: list[str] = []

            for field_name in ("name", "model"):
                value = model_entry.get(field_name)

                if value is None:
                    continue

                if not isinstance(value, str) or not value.strip():
                    raise OllamaResponseError(
                        "Ollama model inventory contains an invalid "
                        f"'{field_name}' identifier."
                    )

                identifiers.append(value)

            if not identifiers:
                raise OllamaResponseError(
                    "Ollama model inventory contains an entry without "
                    "a valid model identifier."
                )

            if self._config.model_name in identifiers:
                return True

        return False

    def _parse_response(self, response_body: bytes) -> GenerationResponse:
        """Decode and validate an Ollama response into domain models."""
        try:
            decoded_body = response_body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise OllamaResponseError(
                "Ollama returned a response that was not valid UTF-8."
            ) from exc

        try:
            payload = json.loads(decoded_body)
        except json.JSONDecodeError as exc:
            raise OllamaResponseError(
                "Ollama returned malformed JSON."
            ) from exc

        if not isinstance(payload, dict):
            raise OllamaResponseError(
                "Ollama response must be a JSON object."
            )

        model_name = self._required_non_empty_string(
            payload,
            "model",
        )
        generated_text = self._required_non_empty_string(
            payload,
            "response",
        )
        done = self._required_boolean(payload, "done")

        finish_reason = self._optional_non_empty_string(
            payload,
            "done_reason",
        )

        input_tokens = self._optional_token_count(
            payload,
            "prompt_eval_count",
        )
        output_tokens = self._optional_token_count(
            payload,
            "eval_count",
        )

        usage = None

        if input_tokens is not None or output_tokens is not None:
            usage = TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        completion_status = (
            CompletionStatus.COMPLETED
            if done
            else CompletionStatus.INCOMPLETE
        )

        try:
            return GenerationResponse(
                text=generated_text,
                model_name=model_name,
                completion_status=completion_status,
                finish_reason=finish_reason,
                usage=usage,
            )
        except (TypeError, ValueError) as exc:
            raise OllamaResponseError(
                "Ollama response could not be normalized."
            ) from exc

    @staticmethod
    def _required_non_empty_string(
        payload: dict[str, object],
        field_name: str,
    ) -> str:
        """Read a required non-empty string from the response object."""
        value = payload.get(field_name)

        if not isinstance(value, str) or not value.strip():
            raise OllamaResponseError(
                f"Ollama response field '{field_name}' "
                "must be a non-empty string."
            )

        return value

    @staticmethod
    def _optional_non_empty_string(
        payload: dict[str, object],
        field_name: str,
    ) -> str | None:
        """Read an optional non-empty string from the response object."""
        value = payload.get(field_name)

        if value is None:
            return None

        if not isinstance(value, str) or not value.strip():
            raise OllamaResponseError(
                f"Ollama response field '{field_name}' "
                "must be None or a non-empty string."
            )

        return value

    @staticmethod
    def _required_boolean(
        payload: dict[str, object],
        field_name: str,
    ) -> bool:
        """Read a required strict boolean from the response object."""
        value = payload.get(field_name)

        if not isinstance(value, bool):
            raise OllamaResponseError(
                f"Ollama response field '{field_name}' must be a boolean."
            )

        return value

    @staticmethod
    def _optional_token_count(
        payload: dict[str, object],
        field_name: str,
    ) -> int | None:
        """Read an optional non-negative integer token count."""
        value = payload.get(field_name)

        if value is None:
            return None

        if isinstance(value, bool) or not isinstance(value, int):
            raise OllamaResponseError(
                f"Ollama response field '{field_name}' "
                "must be a non-negative integer or None."
            )

        if value < 0:
            raise OllamaResponseError(
                f"Ollama response field '{field_name}' cannot be negative."
            )

        return value