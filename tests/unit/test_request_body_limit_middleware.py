"""Tests for the ASGI request-body size boundary."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from plugrag.api.middleware import (
    DEFAULT_MAX_REQUEST_BODY_BYTES,
    RequestBodyLimitMiddleware,
    RequestCorrelationMiddleware,
)

ASGIMessage = dict[str, Any]
ASGIReceive = Callable[[], Awaitable[ASGIMessage]]
ASGISend = Callable[[ASGIMessage], Awaitable[None]]
ASGIApp = Callable[
    [dict[str, Any], ASGIReceive, ASGISend],
    Awaitable[None],
]


def make_scope(
    *,
    headers: list[tuple[bytes, bytes]] | None = None,
    scope_type: str = "http",
) -> dict[str, Any]:
    """Build a minimal ASGI scope."""

    return {
        "type": scope_type,
        "asgi": {
            "version": "3.0",
            "spec_version": "2.3",
        },
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/rag/query",
        "raw_path": b"/v1/rag/query",
        "query_string": b"",
        "root_path": "",
        "headers": headers or [],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }


def run_asgi(
    app: ASGIApp,
    *,
    scope: dict[str, Any],
    messages: list[ASGIMessage],
) -> list[ASGIMessage]:
    """Run an ASGI application and capture sent messages."""

    sent: list[ASGIMessage] = []
    remaining = list(messages)

    async def receive() -> ASGIMessage:
        if remaining:
            return remaining.pop(0)

        return {
            "type": "http.disconnect",
        }

    async def send(message: ASGIMessage) -> None:
        sent.append(message)

    async def exercise() -> None:
        await app(scope, receive, send)

    asyncio.run(exercise())

    return sent


def make_request_messages(
    *chunks: bytes,
) -> list[ASGIMessage]:
    """Build a sequence of request-body messages."""

    return [
        {
            "type": "http.request",
            "body": chunk,
            "more_body": index < len(chunks) - 1,
        }
        for index, chunk in enumerate(chunks)
    ]


def make_echo_app(
    received_bodies: list[bytes],
) -> ASGIApp:
    """Build an app that consumes and records the complete request body."""

    async def app(
        scope: dict[str, Any],
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        body = bytearray()

        while True:
            message = await receive()

            if message["type"] == "http.disconnect":
                break

            if message["type"] != "http.request":
                continue

            body.extend(message.get("body", b""))

            if not message.get("more_body", False):
                break

        received_bodies.append(bytes(body))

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

    return app


def response_status(messages: list[ASGIMessage]) -> int:
    """Extract the response status from captured ASGI messages."""

    for message in messages:
        if message["type"] == "http.response.start":
            return message["status"]

    raise AssertionError("No HTTP response start message was sent.")


def response_body(messages: list[ASGIMessage]) -> bytes:
    """Combine response body messages."""

    return b"".join(
        message.get("body", b"")
        for message in messages
        if message["type"] == "http.response.body"
    )


def response_headers(
    messages: list[ASGIMessage],
) -> dict[bytes, bytes]:
    """Extract response headers."""

    for message in messages:
        if message["type"] == "http.response.start":
            return dict(message.get("headers", []))

    raise AssertionError("No HTTP response start message was sent.")


def test_default_request_body_limit_is_one_mibibyte() -> None:
    """The default limit must be one MiB."""

    assert DEFAULT_MAX_REQUEST_BODY_BYTES == 1024 * 1024


@pytest.mark.parametrize(
    "invalid_limit",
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
def test_invalid_request_body_limits_are_rejected(
    invalid_limit: object,
) -> None:
    """The middleware must reject invalid size configuration."""

    with pytest.raises(ValueError):
        RequestBodyLimitMiddleware(
            app=make_echo_app([]),
            max_request_body_bytes=invalid_limit,  # type: ignore[arg-type]
        )


def test_body_within_limit_is_forwarded() -> None:
    """A request body within the configured limit must reach the app."""

    limit = 8
    body = b"12345678"
    received_bodies: list[bytes] = []

    middleware = RequestBodyLimitMiddleware(
        make_echo_app(received_bodies),
        max_request_body_bytes=limit,
    )

    sent = run_asgi(
        middleware,
        scope=make_scope(
            headers=[
                (b"content-length", str(len(body)).encode("ascii")),
            ]
        ),
        messages=make_request_messages(body),
    )

    assert response_status(sent) == 200
    assert received_bodies == [body]


def test_body_smaller_than_limit_is_forwarded() -> None:
    """A body smaller than the configured limit must be accepted."""

    body = b"hello"
    received_bodies: list[bytes] = []

    middleware = RequestBodyLimitMiddleware(
        make_echo_app(received_bodies),
        max_request_body_bytes=10,
    )

    sent = run_asgi(
        middleware,
        scope=make_scope(
            headers=[
                (b"content-length", b"5"),
            ]
        ),
        messages=make_request_messages(body),
    )

    assert response_status(sent) == 200
    assert received_bodies == [body]


def test_content_length_over_limit_is_rejected_before_reading_body() -> None:
    """An oversized declared body must be rejected without consuming it."""

    received_bodies: list[bytes] = []
    middleware = RequestBodyLimitMiddleware(
        make_echo_app(received_bodies),
        max_request_body_bytes=8,
    )

    sent = run_asgi(
        middleware,
        scope=make_scope(
            headers=[
                (b"content-length", b"9"),
            ]
        ),
        messages=make_request_messages(b"123456789"),
    )

    assert response_status(sent) == 413
    assert received_bodies == []


def test_extremely_long_content_length_is_rejected_without_integer_conversion() -> None:
    """Extremely long decimal headers must be rejected safely."""

    received_bodies: list[bytes] = []

    middleware = RequestBodyLimitMiddleware(
        make_echo_app(received_bodies),
        max_request_body_bytes=8,
    )

    sent = run_asgi(
        middleware,
        scope=make_scope(
            headers=[
                (b"content-length", b"9" * 5000),
            ]
        ),
        messages=[],
    )

    assert response_status(sent) == 413
    assert received_bodies == []


def test_chunked_body_over_limit_is_rejected() -> None:
    """Chunked bodies must be bounded even without Content-Length."""

    received_bodies: list[bytes] = []
    middleware = RequestBodyLimitMiddleware(
        make_echo_app(received_bodies),
        max_request_body_bytes=8,
    )

    sent = run_asgi(
        middleware,
        scope=make_scope(),
        messages=make_request_messages(
            b"1234",
            b"5678",
            b"9",
        ),
    )

    assert response_status(sent) == 413
    assert received_bodies == []


def test_actual_body_size_is_checked_when_content_length_is_too_small() -> None:
    """An inaccurate Content-Length must not bypass the actual byte limit."""

    received_bodies: list[bytes] = []
    middleware = RequestBodyLimitMiddleware(
        make_echo_app(received_bodies),
        max_request_body_bytes=8,
    )

    sent = run_asgi(
        middleware,
        scope=make_scope(
            headers=[
                (b"content-length", b"2"),
            ]
        ),
        messages=make_request_messages(
            b"1234",
            b"56789",
        ),
    )

    assert response_status(sent) == 413
    assert received_bodies == []


def test_duplicate_content_length_headers_do_not_bypass_actual_limit() -> None:
    """Ambiguous Content-Length headers must still be bounded by received bytes."""

    received_bodies: list[bytes] = []
    middleware = RequestBodyLimitMiddleware(
        make_echo_app(received_bodies),
        max_request_body_bytes=8,
    )

    sent = run_asgi(
        middleware,
        scope=make_scope(
            headers=[
                (b"content-length", b"2"),
                (b"content-length", b"2"),
            ]
        ),
        messages=make_request_messages(b"123456789"),
    )

    assert response_status(sent) == 413
    assert received_bodies == []


def test_invalid_content_length_does_not_bypass_actual_limit() -> None:
    """Malformed length headers must not disable received-byte enforcement."""

    received_bodies: list[bytes] = []
    middleware = RequestBodyLimitMiddleware(
        make_echo_app(received_bodies),
        max_request_body_bytes=8,
    )

    sent = run_asgi(
        middleware,
        scope=make_scope(
            headers=[
                (b"content-length", b"not-a-number"),
            ]
        ),
        messages=make_request_messages(b"123456789"),
    )

    assert response_status(sent) == 413
    assert received_bodies == []


def test_zero_length_request_body_is_forwarded() -> None:
    """An empty request body must remain valid."""

    received_bodies: list[bytes] = []
    middleware = RequestBodyLimitMiddleware(
        make_echo_app(received_bodies),
        max_request_body_bytes=8,
    )

    sent = run_asgi(
        middleware,
        scope=make_scope(
            headers=[
                (b"content-length", b"0"),
            ]
        ),
        messages=make_request_messages(b""),
    )

    assert response_status(sent) == 200
    assert received_bodies == [b""]


def test_non_http_scope_is_passed_through_unchanged() -> None:
    """Non-HTTP ASGI scopes must pass through without body processing."""

    received_scope_types: list[str] = []

    async def app(
        scope: dict[str, Any],
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        received_scope_types.append(scope["type"])

    middleware = RequestBodyLimitMiddleware(app)
    scope = make_scope(scope_type="websocket")

    sent = run_asgi(
        middleware,
        scope=scope,
        messages=[],
    )

    assert sent == []
    assert received_scope_types == ["websocket"]
def test_413_response_has_json_content_type_and_valid_body() -> None:
    """Oversized bodies must receive a small, stable JSON error response."""

    middleware = RequestBodyLimitMiddleware(
        make_echo_app([]),
        max_request_body_bytes=4,
    )

    sent = run_asgi(
        middleware,
        scope=make_scope(
            headers=[
                (b"content-length", b"5"),
            ]
        ),
        messages=make_request_messages(b"12345"),
    )

    assert response_status(sent) == 413

    headers = response_headers(sent)

    assert headers[b"content-type"] == b"application/json"
    assert int(headers[b"content-length"]) == len(response_body(sent))

    payload = json.loads(response_body(sent))

    assert payload == {
        "detail": "Request body too large.",
    }


def test_correlation_header_is_added_to_body_limit_response() -> None:
    """Correlation middleware must wrap the body limiter."""

    body_limiter = RequestBodyLimitMiddleware(
        make_echo_app([]),
        max_request_body_bytes=4,
    )
    middleware = RequestCorrelationMiddleware(body_limiter)

    sent = run_asgi(
        middleware,
        scope=make_scope(
            headers=[
                (b"content-length", b"5"),
            ]
        ),
        messages=make_request_messages(b"12345"),
    )

    assert response_status(sent) == 413

    headers = response_headers(sent)

    assert b"x-request-id" in headers
    assert len(headers[b"x-request-id"]) > 0
