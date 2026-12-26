"""
Integration tests for PlugRAG request correlation.

These tests exercise the actual FastAPI ASGI application, including:

    - Application middleware registration.
    - RequestCorrelationMiddleware execution.
    - Request-scoped ContextVar propagation.
    - Structured logging correlation metadata.
    - X-Request-ID response header propagation.
    - Replacement of invalid caller-provided request identifiers.

The tests invoke the ASGI application directly. They do not require
an HTTP client, a running server, or external infrastructure.

The process-wide PlugRAG logger is isolated and restored after each
test to prevent logging configuration from leaking into other tests.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterator
from io import StringIO
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from starlette.types import Message, Scope

import plugrag.bootstrap.app as app_module
from plugrag.config.settings import Settings
from plugrag.observability.logging_config import configure_logging
from plugrag.observability.request_context import get_correlation_id

_TEST_ENDPOINT_LOGGER = logging.getLogger("plugrag.api.correlation_integration")
_TEST_LOG_MESSAGE = "Correlation integration endpoint executed"


class HandlerSnapshot:
    """Capture and restore mutable configuration of a logging handler."""

    def __init__(self, handler: logging.Handler) -> None:
        self.handler = handler
        self.level = handler.level
        self.formatter = handler.formatter
        self.filters = handler.filters[:]
        self.stream = (
            handler.stream
            if isinstance(handler, logging.StreamHandler)
            else None
        )

    def restore(self) -> None:
        """Restore original handler configuration without flushing streams."""

        handler = self.handler

        if isinstance(handler, logging.StreamHandler):
            handler.stream = self.stream

        handler.setLevel(self.level)
        handler.setFormatter(self.formatter)
        handler.filters[:] = self.filters


@pytest.fixture(autouse=True)
def bypass_model_manifest_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep correlation tests independent of external model provisioning."""

    monkeypatch.setattr(
        app_module,
        "resolve_runtime_settings",
        lambda settings: settings,
    )


@pytest.fixture
def isolated_plugrag_logger() -> Iterator[None]:
    """
    Restore the global PlugRAG logger after each integration test.

    This protects unrelated tests from changes made by configure_logging().
    Only handlers introduced during the test are detached and closed.
    """

    logger = logging.getLogger("plugrag")

    original_level = logger.level
    original_propagate = logger.propagate
    original_disabled = logger.disabled
    original_handlers = logger.handlers[:]
    original_filters = logger.filters[:]

    handler_snapshots = [
        HandlerSnapshot(handler)
        for handler in original_handlers
    ]

    try:
        yield

    finally:
        for handler in logger.handlers[:]:
            if handler not in original_handlers:
                logger.removeHandler(handler)
                handler.close()

        logger.handlers[:] = original_handlers
        logger.filters[:] = original_filters
        logger.setLevel(original_level)
        logger.propagate = original_propagate
        logger.disabled = original_disabled

        for snapshot in handler_snapshots:
            snapshot.restore()


def _make_scope(headers: list[tuple[bytes, bytes]]) -> Scope:
    """Construct a valid HTTP ASGI scope for the test endpoint."""

    return {
        "type": "http",
        "asgi": {
            "version": "3.0",
            "spec_version": "2.3",
        },
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/_test/correlation",
        "raw_path": b"/_test/correlation",
        "query_string": b"",
        "root_path": "",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
        "state": {},
    }


async def _receive_request() -> Message:
    """Provide the request event consumed by the ASGI application."""

    return {
        "type": "http.request",
        "body": b"",
        "more_body": False,
    }


async def _invoke_asgi_application(
    app: Any,
    headers: list[tuple[bytes, bytes]],
) -> list[Message]:
    """
    Invoke the FastAPI application through its actual ASGI interface.

    The application lifespan is entered so startup dependencies are
    published normally. Container construction remains mocked.
    """

    messages: list[Message] = []

    async def capture_send(message: Message) -> None:
        messages.append(message)

    async with app.router.lifespan_context(app):
        await app(
            _make_scope(headers),
            _receive_request,
            capture_send,
        )

    return messages


def _extract_response(
    messages: list[Message],
) -> tuple[int, dict[bytes, bytes], dict[str, Any]]:
    """Extract the HTTP status, headers, and JSON response body."""

    response_starts = [
        message
        for message in messages
        if message["type"] == "http.response.start"
    ]

    assert len(response_starts) == 1

    response_start = response_starts[0]

    response_headers = {
        name.lower(): value
        for name, value in response_start.get("headers", [])
    }

    response_body = b"".join(
        message.get("body", b"")
        for message in messages
        if message["type"] == "http.response.body"
    )

    return (
        response_start["status"],
        response_headers,
        json.loads(response_body),
    )


def _extract_endpoint_log(
    output: StringIO,
) -> dict[str, Any]:
    """Return the single structured log record emitted by the endpoint."""

    log_records = [
        json.loads(line)
        for line in output.getvalue().splitlines()
        if line.strip()
    ]

    endpoint_records = [
        record
        for record in log_records
        if record["message"] == _TEST_LOG_MESSAGE
    ]

    assert len(endpoint_records) == 1

    return endpoint_records[0]


def _make_test_application(
    monkeypatch: Any,
    output: StringIO,
) -> Any:
    """
    Create an isolated FastAPI application for correlation tests.

    The test endpoint deliberately emits a log record so the complete
    request-context-to-structured-log path can be verified.

    Container construction is replaced with a lightweight test double.
    The replacement accepts the telemetry keyword used by the production
    application, keeping the mock compatible with its interface.
    """

    container = MagicMock(name="PlugRAGIntegrationContainer")
    container.rag_orchestration_service = MagicMock(
        name="rag_orchestration_service"
    )
    container.retrieval_top_k = 5

    monkeypatch.setattr(
        app_module,
        "build_container",
        lambda settings, *, telemetry=None: container,
    )

    settings = Settings()
    app = app_module.create_app(settings)

    # Direct the dedicated PlugRAG logger into an isolated test stream.
    configure_logging(settings.log_level, stream=output)

    def correlation_endpoint() -> dict[str, str | None]:
        """Expose the active request ID and emit a structured log."""

        correlation_id = get_correlation_id()

        _TEST_ENDPOINT_LOGGER.info(_TEST_LOG_MESSAGE)

        return {"correlation_id": correlation_id}

    app.add_api_route(
        "/_test/correlation",
        correlation_endpoint,
        methods=["GET"],
        include_in_schema=False,
    )

    return app


class TestRequestCorrelationIntegration:
    """End-to-end tests for correlation across the FastAPI ASGI stack."""

    def test_supplied_request_id_reaches_endpoint_logs_and_response(
        self,
        monkeypatch: Any,
        isolated_plugrag_logger: None,
    ) -> None:
        """A caller-provided ID must remain consistent across all layers."""

        async def scenario() -> None:
            output = StringIO()
            app = _make_test_application(monkeypatch, output)

            supplied_id = "integration-request-123"

            messages = await _invoke_asgi_application(
                app,
                headers=[
                    (b"x-request-id", supplied_id.encode("ascii")),
                ],
            )

            status_code, response_headers, response_body = (
                _extract_response(messages)
            )

            assert status_code == 200
            assert response_body["correlation_id"] == supplied_id
            assert response_headers[b"x-request-id"].decode("ascii") == (
                supplied_id
            )

            endpoint_record = _extract_endpoint_log(output)

            assert endpoint_record["correlation_id"] == supplied_id

        asyncio.run(scenario())

    def test_generated_request_id_reaches_endpoint_logs_and_response(
        self,
        monkeypatch: Any,
        isolated_plugrag_logger: None,
    ) -> None:
        """A generated UUID must propagate through the complete stack."""

        async def scenario() -> None:
            output = StringIO()
            app = _make_test_application(monkeypatch, output)

            messages = await _invoke_asgi_application(
                app,
                headers=[],
            )

            status_code, response_headers, response_body = (
                _extract_response(messages)
            )

            assert status_code == 200

            response_request_id = response_headers[b"x-request-id"].decode(
                "ascii"
            )

            parsed_request_id = UUID(response_request_id)
            assert str(parsed_request_id) == response_request_id

            assert response_body["correlation_id"] == response_request_id

            endpoint_record = _extract_endpoint_log(output)

            assert endpoint_record["correlation_id"] == response_request_id

        asyncio.run(scenario())

    def test_invalid_request_id_is_replaced_and_propagated(
        self,
        monkeypatch: Any,
        isolated_plugrag_logger: None,
    ) -> None:
        """
        An invalid caller-provided ID must be replaced with a valid UUID.

        The replacement must be identical at the endpoint, response header,
        and structured logging boundary.
        """

        async def scenario() -> None:
            output = StringIO()
            app = _make_test_application(monkeypatch, output)

            invalid_id = "invalid request id containing spaces"

            messages = await _invoke_asgi_application(
                app,
                headers=[
                    (b"x-request-id", invalid_id.encode("ascii")),
                ],
            )

            status_code, response_headers, response_body = (
                _extract_response(messages)
            )

            assert status_code == 200

            response_request_id = response_headers[b"x-request-id"].decode(
                "ascii"
            )

            parsed_request_id = UUID(response_request_id)
            assert str(parsed_request_id) == response_request_id
            assert response_request_id != invalid_id

            assert response_body["correlation_id"] == response_request_id

            endpoint_record = _extract_endpoint_log(output)

            assert endpoint_record["correlation_id"] == response_request_id

        asyncio.run(scenario())


__all__ = ["TestRequestCorrelationIntegration"]
