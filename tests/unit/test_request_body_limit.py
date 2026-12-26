"""
Unit tests for PlugRAG HTTP request-body size enforcement.

Tests invoke the pure ASGI middleware directly and use asyncio.run()
so they do not require an additional pytest asyncio plugin.
"""

from __future__ import annotations

import asyncio

import pytest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from plugrag.api.middleware import (
    DEFAULT_MAX_REQUEST_BODY_BYTES,
    RequestBodyLimitMiddleware,
    RequestCorrelationMiddleware,
)


def make_scope(
    *,
    scope_type: str = "http",
    headers: list[tuple[bytes, bytes]] | None = None,
) -> Scope:
    """Build a minimal ASGI scope."""

    return {
        "type": scope_type,
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/test",
        "raw_path": b"/test",
        "query_string": b"",
        "root_path": "",
        "headers": headers or [],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }


def response_status(messages: list[Message]) -> int:
    """Return the status from the single response-start message."""

    starts = [
        message
        for message in messages
        if message["type"] == "http.response.start"
    ]

    assert len(starts) == 1
    return starts[0]["status"]


def response_body(messages: list[Message]) -> bytes:
    """Join response body messages."""

    return b"".join(
        message.get("body", b"")
        for message in messages
        if message["type"] == "http.response.body"
    )


class TestRequestBodyLimitMiddleware:
    """Tests for request-body size enforcement."""

    def test_default_limit_is_one_mib(self) -> None:
        assert DEFAULT_MAX_REQUEST_BODY_BYTES == 1024 * 1024

    @pytest.mark.parametrize(
        "value",
        [
            0,
            -1,
            True,
            False,
            1.5,
            "1024",
            None,
        ],
    )
    def test_rejects_invalid_limit_configuration(self, value: object) -> None:
        async def app(
            scope: Scope,
            receive: Receive,
            send: Send,
        ) -> None:
            pass

        with pytest.raises(
            ValueError,
            match="max_request_body_bytes must be a positive integer",
        ):
            RequestBodyLimitMiddleware(
                app,
                max_request_body_bytes=value,  # type: ignore[arg-type]
            )

    def test_rejects_declared_content_length_above_limit(self) -> None:
        async def scenario() -> None:
            app_called = False
            receive_called = False
            messages: list[Message] = []

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                nonlocal app_called
                app_called = True

            async def receive() -> Message:
                nonlocal receive_called
                receive_called = True
                return {
                    "type": "http.request",
                    "body": b"",
                    "more_body": False,
                }

            async def send(message: Message) -> None:
                messages.append(message)

            middleware = RequestBodyLimitMiddleware(
                app,
                max_request_body_bytes=4,
            )

            await middleware(
                make_scope(
                    headers=[(b"content-length", b"5")],
                ),
                receive,
                send,
            )

            assert not app_called
            assert not receive_called
            assert response_status(messages) == 413
            assert response_body(messages) == (
                b'{"detail":"Request body too large."}'
            )

        asyncio.run(scenario())

    def test_accepts_declared_content_length_equal_to_limit(self) -> None:
        async def scenario() -> None:
            received_bodies: list[bytes] = []
            messages: list[Message] = []

            async def receive() -> Message:
                return {
                    "type": "http.request",
                    "body": b"1234",
                    "more_body": False,
                }

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                request_message = await receive()
                received_bodies.append(request_message["body"])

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

            async def capture_send(message: Message) -> None:
                messages.append(message)

            middleware = RequestBodyLimitMiddleware(
                app,
                max_request_body_bytes=4,
            )

            await middleware(
                make_scope(
                    headers=[(b"content-length", b"4")],
                ),
                receive,
                capture_send,
            )

            assert received_bodies == [b"1234"]
            assert response_status(messages) == 200

        asyncio.run(scenario())

    def test_accepts_body_without_content_length_at_exact_limit(
        self,
    ) -> None:
        async def scenario() -> None:
            messages: list[Message] = []
            received_bodies: list[bytes] = []

            async def receive() -> Message:
                return {
                    "type": "http.request",
                    "body": b"12345",
                    "more_body": False,
                }

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                request_message = await receive()
                received_bodies.append(request_message["body"])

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

            async def capture_send(message: Message) -> None:
                messages.append(message)

            await RequestBodyLimitMiddleware(
                app,
                max_request_body_bytes=5,
            )(
                make_scope(),
                receive,
                capture_send,
            )

            assert received_bodies == [b"12345"]
            assert response_status(messages) == 200

        asyncio.run(scenario())

    def test_rejects_chunked_body_above_limit_without_content_length(
        self,
    ) -> None:
        async def scenario() -> None:
            chunks = [
                {
                    "type": "http.request",
                    "body": b"123",
                    "more_body": True,
                },
                {
                    "type": "http.request",
                    "body": b"456",
                    "more_body": False,
                },
            ]
            receive_count = 0
            app_called = False
            messages: list[Message] = []

            async def receive() -> Message:
                nonlocal receive_count
                message = chunks[receive_count]
                receive_count += 1
                return message

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                nonlocal app_called
                app_called = True

            async def capture_send(message: Message) -> None:
                messages.append(message)

            middleware = RequestBodyLimitMiddleware(
                app,
                max_request_body_bytes=5,
            )

            await middleware(
                make_scope(),
                receive,
                capture_send,
            )

            assert not app_called
            assert receive_count == 2
            assert response_status(messages) == 413

        asyncio.run(scenario())

    def test_actual_body_size_is_checked_even_when_header_is_smaller(
        self,
    ) -> None:
        async def scenario() -> None:
            messages: list[Message] = []
            app_called = False

            async def receive() -> Message:
                return {
                    "type": "http.request",
                    "body": b"123456",
                    "more_body": False,
                }

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                nonlocal app_called
                app_called = True

            async def capture_send(message: Message) -> None:
                messages.append(message)

            middleware = RequestBodyLimitMiddleware(
                app,
                max_request_body_bytes=5,
            )

            await middleware(
                make_scope(
                    headers=[(b"content-length", b"1")],
                ),
                receive,
                capture_send,
            )

            assert not app_called
            assert response_status(messages) == 413

        asyncio.run(scenario())

    def test_rejects_duplicate_content_length_using_actual_size(
        self,
    ) -> None:
        async def scenario() -> None:
            messages: list[Message] = []

            async def receive() -> Message:
                return {
                    "type": "http.request",
                    "body": b"123456",
                    "more_body": False,
                }

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                pytest.fail("Oversized request must not reach the app.")

            async def capture_send(message: Message) -> None:
                messages.append(message)

            middleware = RequestBodyLimitMiddleware(
                app,
                max_request_body_bytes=5,
            )

            await middleware(
                make_scope(
                    headers=[
                        (b"content-length", b"1"),
                        (b"content-length", b"2"),
                    ],
                ),
                receive,
                capture_send,
            )

            assert response_status(messages) == 413

        asyncio.run(scenario())

    def test_rejects_invalid_content_length_using_actual_size(self) -> None:
        async def scenario() -> None:
            messages: list[Message] = []

            async def receive() -> Message:
                return {
                    "type": "http.request",
                    "body": b"123456",
                    "more_body": False,
                }

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                pytest.fail("Oversized request must not reach the app.")

            async def capture_send(message: Message) -> None:
                messages.append(message)

            middleware = RequestBodyLimitMiddleware(
                app,
                max_request_body_bytes=5,
            )

            await middleware(
                make_scope(
                    headers=[(b"content-length", b"invalid")],
                ),
                receive,
                capture_send,
            )

            assert response_status(messages) == 413

        asyncio.run(scenario())

    def test_rejects_extremely_long_declared_content_length(self) -> None:
        async def scenario() -> None:
            messages: list[Message] = []
            receive_called = False

            async def receive() -> Message:
                nonlocal receive_called
                receive_called = True
                return {
                    "type": "http.request",
                    "body": b"",
                    "more_body": False,
                }

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                pytest.fail("Oversized request must not reach the app.")

            async def capture_send(message: Message) -> None:
                messages.append(message)

            await RequestBodyLimitMiddleware(
                app,
                max_request_body_bytes=5,
            )(
                make_scope(
                    headers=[(b"content-length", b"9" * 5000)],
                ),
                receive,
                capture_send,
            )

            assert not receive_called
            assert response_status(messages) == 413

        asyncio.run(scenario())

    def test_passes_complete_buffered_body_to_downstream_app(self) -> None:
        async def scenario() -> None:
            chunks = [
                {
                    "type": "http.request",
                    "body": b"first",
                    "more_body": True,
                },
                {
                    "type": "http.request",
                    "body": b"-second",
                    "more_body": False,
                },
            ]
            receive_count = 0
            received_messages: list[Message] = []
            messages: list[Message] = []

            async def receive() -> Message:
                nonlocal receive_count
                message = chunks[receive_count]
                receive_count += 1
                return message

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                received_messages.append(await receive())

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

            async def capture_send(message: Message) -> None:
                messages.append(message)

            middleware = RequestBodyLimitMiddleware(
                app,
                max_request_body_bytes=12,
            )

            await middleware(
                make_scope(),
                receive,
                capture_send,
            )

            assert received_messages == [
                {
                    "type": "http.request",
                    "body": b"first-second",
                    "more_body": False,
                }
            ]
            assert receive_count == 2
            assert response_status(messages) == 200

        asyncio.run(scenario())

    def test_does_not_invoke_app_when_client_disconnects_mid_body(
        self,
    ) -> None:
        async def scenario() -> None:
            messages: list[Message] = []
            app_called = False

            async def receive() -> Message:
                return {"type": "http.disconnect"}

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                nonlocal app_called
                app_called = True

            async def capture_send(message: Message) -> None:
                messages.append(message)

            await RequestBodyLimitMiddleware(
                app,
                max_request_body_bytes=5,
            )(
                make_scope(),
                receive,
                capture_send,
            )

            assert not app_called
            assert messages == []

        asyncio.run(scenario())

    def test_passes_non_http_scope_through_unchanged(self) -> None:
        async def scenario() -> None:
            received_scopes: list[Scope] = []

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                received_scopes.append(scope)

            async def receive() -> Message:
                pytest.fail("Non-HTTP scopes must not consume request messages.")

            async def send(message: Message) -> None:
                pytest.fail("Non-HTTP scopes must not emit HTTP responses.")

            scope: Scope = {"type": "websocket"}

            await RequestBodyLimitMiddleware(app)(
                scope,
                receive,
                send,
            )

            assert received_scopes == [scope]

        asyncio.run(scenario())


class TestRequestBodyLimitCorrelation:
    """Tests that rejected requests retain correlation response headers."""

    def test_oversized_request_still_receives_request_id(self) -> None:
        async def scenario() -> None:
            messages: list[Message] = []

            async def app(
                scope: Scope,
                receive: Receive,
                send: Send,
            ) -> None:
                pytest.fail("Oversized request must not reach the app.")

            async def receive() -> Message:
                pytest.fail("Declared oversized request must be rejected early.")

            async def capture_send(message: Message) -> None:
                messages.append(message)

            # Match the middleware wrapping order used by create_app:
            # correlation is outermost and body limiting is inside it.
            middleware: ASGIApp = RequestCorrelationMiddleware(
                RequestBodyLimitMiddleware(
                    app,
                    max_request_body_bytes=4,
                )
            )

            await middleware(
                make_scope(
                    headers=[
                        (b"content-length", b"5"),
                        (b"x-request-id", b"body-limit-test"),
                    ],
                ),
                receive,
                capture_send,
            )

            assert response_status(messages) == 413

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

            assert request_id_headers == [b"body-limit-test"]

        asyncio.run(scenario())
