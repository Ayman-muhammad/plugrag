"""
Unit tests for PlugRAG request correlation middleware.

The middleware is asynchronous because it implements the ASGI protocol.
Tests use asyncio.run() so they do not require an additional pytest
asyncio plugin.
"""

from __future__ import annotations

import asyncio

import pytest
from starlette.types import Message, Receive, Scope, Send

from plugrag.api.middleware import RequestCorrelationMiddleware
from plugrag.observability.request_context import get_correlation_id


def make_scope(
    *,
    scope_type: str = "http",
    headers: list[tuple[bytes, bytes]] | None = None,
) -> Scope:
    """Build a minimal ASGI scope for middleware tests."""

    return {
        "type": scope_type,
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/test",
        "raw_path": b"/test",
        "query_string": b"",
        "root_path": "",
        "headers": headers or [],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }


async def empty_receive() -> Message:
    """Provide a minimal ASGI receive callable."""

    return {
        "type": "http.request",
        "body": b"",
        "more_body": False,
    }


async def unused_send(message: Message) -> None:
    """ASGI send callable for tests that do not emit response messages."""


def get_response_request_id(messages: list[Message]) -> str:
    """Extract the response X-Request-ID header."""

    response_starts = [
        message
        for message in messages
        if message["type"] == "http.response.start"
    ]

    assert len(response_starts) == 1

    values = [
        value
        for name, value in response_starts[0]["headers"]
        if name.lower() == b"x-request-id"
    ]

    assert len(values) == 1

    return values[0].decode("ascii")


class TestRequestCorrelationMiddleware:
    """Tests for request correlation behavior."""

    @pytest.mark.parametrize(
        "request_id",
        [
            "request-123",
            "abc_DEF-123",
            "a",
            "x" * 128,
        ],
    )
    def test_accepts_valid_request_id(self, request_id: str) -> None:
        async def scenario() -> None:
            observed_ids: list[str | None] = []

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                observed_ids.append(get_correlation_id())

                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [],
                    }
                )
                await send(
                    {
                        "type": "http.response.body",
                        "body": b"ok",
                        "more_body": False,
                    }
                )

            middleware = RequestCorrelationMiddleware(app)
            messages: list[Message] = []

            async def capture_send(message: Message) -> None:
                messages.append(message)

            await middleware(
                make_scope(
                    headers=[(b"x-request-id", request_id.encode("ascii"))]
                ),
                empty_receive,
                capture_send,
            )

            assert observed_ids == [request_id]
            assert get_response_request_id(messages) == request_id

        asyncio.run(scenario())

    def test_generates_id_when_header_is_missing(self) -> None:
        async def scenario() -> None:
            observed_ids: list[str | None] = []

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                observed_ids.append(get_correlation_id())

                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [],
                    }
                )
                await send(
                    {
                        "type": "http.response.body",
                        "body": b"ok",
                        "more_body": False,
                    }
                )

            messages: list[Message] = []

            async def capture_send(message: Message) -> None:
                messages.append(message)

            await RequestCorrelationMiddleware(app)(
                make_scope(),
                empty_receive,
                capture_send,
            )

            request_id = observed_ids[0]

            assert request_id is not None
            assert len(request_id) == 36
            assert get_response_request_id(messages) == request_id

        asyncio.run(scenario())

    @pytest.mark.parametrize(
        "raw_value",
        [
            b"",
            b" ",
            b"invalid request id",
            b"bad/value",
            b"bad\x00value",
            b"x" * 129,
            b"\xff",
        ],
    )
    def test_replaces_invalid_request_id(self, raw_value: bytes) -> None:
        async def scenario() -> None:
            observed_ids: list[str | None] = []

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                observed_ids.append(get_correlation_id())

                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [],
                    }
                )
                await send(
                    {
                        "type": "http.response.body",
                        "body": b"ok",
                        "more_body": False,
                    }
                )

            messages: list[Message] = []

            async def capture_send(message: Message) -> None:
                messages.append(message)

            await RequestCorrelationMiddleware(app)(
                make_scope(headers=[(b"x-request-id", raw_value)]),
                empty_receive,
                capture_send,
            )

            request_id = observed_ids[0]

            assert request_id is not None
            assert request_id != raw_value.decode("ascii", errors="ignore")
            assert get_response_request_id(messages) == request_id

        asyncio.run(scenario())

    def test_replaces_duplicate_request_id_headers(self) -> None:
        async def scenario() -> None:
            observed_ids: list[str | None] = []

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                observed_ids.append(get_correlation_id())

                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [],
                    }
                )
                await send(
                    {
                        "type": "http.response.body",
                        "body": b"ok",
                        "more_body": False,
                    }
                )

            messages: list[Message] = []

            async def capture_send(message: Message) -> None:
                messages.append(message)

            await RequestCorrelationMiddleware(app)(
                make_scope(
                    headers=[
                        (b"x-request-id", b"first"),
                        (b"x-request-id", b"second"),
                    ]
                ),
                empty_receive,
                capture_send,
            )

            assert observed_ids[0] not in {"first", "second"}
            assert get_response_request_id(messages) == observed_ids[0]

        asyncio.run(scenario())

    def test_replaces_existing_response_request_id(self) -> None:
        async def scenario() -> None:
            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [
                            (b"x-request-id", b"untrusted-response-value"),
                            (b"content-type", b"text/plain"),
                        ],
                    }
                )
                await send(
                    {
                        "type": "http.response.body",
                        "body": b"ok",
                        "more_body": False,
                    }
                )

            messages: list[Message] = []

            async def capture_send(message: Message) -> None:
                messages.append(message)

            await RequestCorrelationMiddleware(app)(
                make_scope(headers=[(b"x-request-id", b"trusted-request")]),
                empty_receive,
                capture_send,
            )

            response_start = next(
                message
                for message in messages
                if message["type"] == "http.response.start"
            )

            request_id_headers = [
                value
                for name, value in response_start["headers"]
                if name.lower() == b"x-request-id"
            ]

            assert request_id_headers == [b"trusted-request"]
            assert (
                b"content-type",
                b"text/plain",
            ) in response_start["headers"]

        asyncio.run(scenario())

    def test_preserves_streaming_response_messages(self) -> None:
        async def scenario() -> None:
            response_bodies = [
                b"first chunk",
                b"second chunk",
                b"",
            ]

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [],
                    }
                )

                for index, body in enumerate(response_bodies):
                    await send(
                        {
                            "type": "http.response.body",
                            "body": body,
                            "more_body": index < len(response_bodies) - 1,
                        }
                    )

            messages: list[Message] = []

            async def capture_send(message: Message) -> None:
                messages.append(message)

            await RequestCorrelationMiddleware(app)(
                make_scope(),
                empty_receive,
                capture_send,
            )

            actual_bodies = [
                message["body"]
                for message in messages
                if message["type"] == "http.response.body"
            ]

            assert actual_bodies == response_bodies

        asyncio.run(scenario())

    def test_restores_context_after_downstream_exception(self) -> None:
        async def scenario() -> None:
            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                assert get_correlation_id() == "exception-request"
                raise RuntimeError("downstream failure")

            with pytest.raises(RuntimeError, match="downstream failure"):
                await RequestCorrelationMiddleware(app)(
                    make_scope(
                        headers=[(b"x-request-id", b"exception-request")]
                    ),
                    empty_receive,
                    unused_send,
                )

            assert get_correlation_id() is None

        asyncio.run(scenario())

    def test_restores_previous_context_after_request(self) -> None:
        async def scenario() -> None:
            from plugrag.observability.request_context import (
                reset_correlation_id,
                set_correlation_id,
            )

            original_token = set_correlation_id("outer-context")

            try:

                async def app(
                    scope: Scope,
                    receive: Receive,
                    send: Send,
                ) -> None:
                    assert get_correlation_id() == "inner-request"

                    await send(
                        {
                            "type": "http.response.start",
                            "status": 200,
                            "headers": [],
                        }
                    )
                    await send(
                        {
                            "type": "http.response.body",
                            "body": b"ok",
                            "more_body": False,
                        }
                    )

                await RequestCorrelationMiddleware(app)(
                    make_scope(
                        headers=[(b"x-request-id", b"inner-request")]
                    ),
                    empty_receive,
                    unused_send,
                )

                assert get_correlation_id() == "outer-context"

            finally:
                reset_correlation_id(original_token)

        asyncio.run(scenario())

    def test_passes_non_http_scopes_through_unchanged(self) -> None:
        async def scenario() -> None:
            received_scopes: list[Scope] = []

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                received_scopes.append(scope)

            scope = {"type": "websocket"}

            await RequestCorrelationMiddleware(app)(
                scope,
                empty_receive,
                unused_send,
            )

            assert received_scopes == [scope]
            assert get_correlation_id() is None

        asyncio.run(scenario())

    def test_context_is_restored_when_send_raises(self) -> None:
        async def scenario() -> None:
            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [],
                    }
                )

            async def failing_send(message: Message) -> None:
                raise RuntimeError("send failure")

            with pytest.raises(RuntimeError, match="send failure"):
                await RequestCorrelationMiddleware(app)(
                    make_scope(headers=[(b"x-request-id", b"send-failure")]),
                    empty_receive,
                    failing_send,
                )

            assert get_correlation_id() is None

        asyncio.run(scenario())
