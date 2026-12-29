"""Tests for the upload-specific ASGI request-body limit middleware."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

import pytest

from plugrag.api.middleware import (
    RequestBodyLimitMiddleware,
    RequestCorrelationMiddleware,
    UploadRequestBodyLimitMiddleware,
)
from plugrag.bootstrap.app import create_app
from plugrag.config.settings import Settings

UPLOAD_PATH = "/v1/documents"
TOO_LARGE_BODY = b'{"detail":"Request body too large."}'


def make_scope(
    *,
    method: str = "POST",
    path: str = UPLOAD_PATH,
    headers: list[tuple[bytes, bytes]] | None = None,
    scope_type: str = "http",
) -> dict[str, Any]:
    """Build a minimal ASGI scope."""

    return {
        "type": scope_type,
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers or [],
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 12345),
    }


def make_request_messages(
    *chunks: bytes,
) -> list[dict[str, Any]]:
    """Build ASGI request messages from body chunks."""

    if not chunks:
        chunks = (b"",)

    return [
        {
            "type": "http.request",
            "body": chunk,
            "more_body": index < len(chunks) - 1,
        }
        for index, chunk in enumerate(chunks)
    ]


async def invoke(
    middleware: Any,
    *,
    scope: dict[str, Any] | None = None,
    messages: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Invoke ASGI middleware and return sent messages and receive count."""

    sent: list[dict[str, Any]] = []
    request_messages = list(
        messages if messages is not None else make_request_messages()
    )
    receive_count = 0

    async def receive() -> dict[str, Any]:
        nonlocal receive_count

        receive_count += 1

        if request_messages:
            return request_messages.pop(0)

        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    await middleware(
        scope or make_scope(),
        receive,
        send,
    )

    return sent, receive_count


async def consume_request(receive: Any) -> bytes:
    """Consume an entire ASGI request body."""

    chunks: list[bytes] = []

    while True:
        message = await receive()

        if message["type"] == "http.disconnect":
            break

        chunks.append(message.get("body", b""))

        if not message.get("more_body", False):
            break

    return b"".join(chunks)


def response_status(messages: list[dict[str, Any]]) -> int:
    """Return the HTTP response status from ASGI messages."""

    return next(
        message["status"]
        for message in messages
        if message["type"] == "http.response.start"
    )


def response_body(messages: list[dict[str, Any]]) -> bytes:
    """Combine HTTP response body messages."""

    return b"".join(
        message.get("body", b"")
        for message in messages
        if message["type"] == "http.response.body"
    )


def response_headers(
    messages: list[dict[str, Any]],
) -> list[tuple[bytes, bytes]]:
    """Return HTTP response headers."""

    return next(
        message["headers"]
        for message in messages
        if message["type"] == "http.response.start"
    )


def make_upload_middleware(
    app: Any,
    limit: int = 10,
) -> UploadRequestBodyLimitMiddleware:
    """Construct upload middleware with a small test limit."""

    return UploadRequestBodyLimitMiddleware(
        app,
        max_upload_request_bytes=limit,
    )


def test_upload_limit_requires_positive_integer() -> None:
    async def app(scope: Any, receive: Any, send: Any) -> None:
        return None

    for invalid_limit in (0, -1, True, False, 1.5, "10", None):
        with pytest.raises((TypeError, ValueError)):
            make_upload_middleware(app, invalid_limit)


def test_exact_limit_is_accepted() -> None:
    async def app(scope: Any, receive: Any, send: Any) -> None:
        body = await consume_request(receive)
        assert body == b"1234567890"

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
                "body": b"accepted",
                "more_body": False,
            }
        )

    middleware = make_upload_middleware(app, limit=10)

    messages, _ = asyncio.run(
        invoke(
            middleware,
            messages=make_request_messages(b"1234", b"567890"),
        )
    )

    assert response_status(messages) == 200
    assert response_body(messages) == b"accepted"


def test_exact_limit_is_accepted_without_content_length() -> None:
    async def app(scope: Any, receive: Any, send: Any) -> None:
        body = await consume_request(receive)
        assert body == b"1234567890"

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
                "body": b"accepted",
                "more_body": False,
            }
        )

    middleware = make_upload_middleware(app, limit=10)

    messages, _ = asyncio.run(
        invoke(
            middleware,
            messages=make_request_messages(b"1234567890"),
        )
    )

    assert response_status(messages) == 200


def test_declared_content_length_over_limit_is_rejected_early() -> None:
    app_called = False

    async def app(scope: Any, receive: Any, send: Any) -> None:
        nonlocal app_called
        app_called = True

    middleware = make_upload_middleware(app, limit=10)

    messages, receive_count = asyncio.run(
        invoke(
            middleware,
            scope=make_scope(
                headers=[(b"content-length", b"11")]
            ),
        )
    )

    assert response_status(messages) == 413
    assert response_body(messages) == TOO_LARGE_BODY
    assert app_called is False
    assert receive_count == 0


def test_actual_body_over_limit_is_rejected_without_content_length() -> None:
    async def app(scope: Any, receive: Any, send: Any) -> None:
        await consume_request(receive)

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
                "body": b"accepted",
                "more_body": False,
            }
        )

    middleware = make_upload_middleware(app, limit=10)

    messages, _ = asyncio.run(
        invoke(
            middleware,
            messages=make_request_messages(b"123456", b"78901"),
        )
    )

    assert response_status(messages) == 413
    assert response_body(messages) == TOO_LARGE_BODY


def test_actual_body_is_counted_even_when_content_length_is_too_small() -> None:
    async def app(scope: Any, receive: Any, send: Any) -> None:
        await consume_request(receive)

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
                "body": b"accepted",
                "more_body": False,
            }
        )

    middleware = make_upload_middleware(app, limit=10)

    messages, _ = asyncio.run(
        invoke(
            middleware,
            scope=make_scope(
                headers=[(b"content-length", b"2")]
            ),
            messages=make_request_messages(b"12345678901"),
        )
    )

    assert response_status(messages) == 413


@pytest.mark.parametrize(
    "headers",
    [
        [(b"content-length", b"invalid")],
        [
            (b"content-length", b"2"),
            (b"content-length", b"3"),
        ],
        [(b"content-length", b"-1")],
    ],
)
def test_invalid_or_duplicate_content_length_does_not_bypass_counting(
    headers: list[tuple[bytes, bytes]],
) -> None:
    async def app(scope: Any, receive: Any, send: Any) -> None:
        await consume_request(receive)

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
                "body": b"accepted",
                "more_body": False,
            }
        )

    middleware = make_upload_middleware(app, limit=10)

    messages, _ = asyncio.run(
        invoke(
            middleware,
            scope=make_scope(headers=headers),
            messages=make_request_messages(b"12345678901"),
        )
    )

    assert response_status(messages) == 413


def test_extremely_large_content_length_is_rejected_early() -> None:
    app_called = False

    async def app(scope: Any, receive: Any, send: Any) -> None:
        nonlocal app_called
        app_called = True

    middleware = make_upload_middleware(app, limit=10)

    messages, receive_count = asyncio.run(
        invoke(
            middleware,
            scope=make_scope(
                headers=[
                    (
                        b"content-length",
                        b"9" * 1000,
                    )
                ]
            ),
        )
    )

    assert response_status(messages) == 413
    assert app_called is False
    assert receive_count == 0


def test_request_chunks_are_forwarded_without_body_replay() -> None:
    observed_chunks: list[bytes] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        while True:
            message = await receive()

            if message["type"] == "http.disconnect":
                break

            observed_chunks.append(message.get("body", b""))

            if not message.get("more_body", False):
                break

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
                "body": b"accepted",
                "more_body": False,
            }
        )

    middleware = make_upload_middleware(app, limit=20)

    messages, _ = asyncio.run(
        invoke(
            middleware,
            messages=make_request_messages(
                b"first",
                b"second",
                b"third",
            ),
        )
    )

    assert response_status(messages) == 200
    assert observed_chunks == [b"first", b"second", b"third"]


def test_parser_exception_after_overflow_becomes_413() -> None:
    async def app(scope: Any, receive: Any, send: Any) -> None:
        await consume_request(receive)
        raise ValueError("Multipart parsing failed.")

    middleware = make_upload_middleware(app, limit=10)

    messages, _ = asyncio.run(
        invoke(
            middleware,
            messages=make_request_messages(b"12345678901"),
        )
    )

    assert response_status(messages) == 413
    assert response_body(messages) == TOO_LARGE_BODY


def test_parser_exception_without_overflow_propagates() -> None:
    async def app(scope: Any, receive: Any, send: Any) -> None:
        await consume_request(receive)
        raise ValueError("Multipart parsing failed.")

    middleware = make_upload_middleware(app, limit=10)

    with pytest.raises(ValueError, match="Multipart parsing failed"):
        asyncio.run(
            invoke(
                middleware,
                messages=make_request_messages(b"12345"),
            )
        )


def test_unconsumed_request_is_drained_and_overflow_is_rejected() -> None:
    async def app(scope: Any, receive: Any, send: Any) -> None:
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
                "body": b"accepted",
                "more_body": False,
            }
        )

    middleware = make_upload_middleware(app, limit=10)

    messages, receive_count = asyncio.run(
        invoke(
            middleware,
            messages=make_request_messages(b"123456", b"78901"),
        )
    )

    assert response_status(messages) == 413
    assert response_body(messages) == TOO_LARGE_BODY
    assert receive_count == 2


def test_unconsumed_request_within_limit_keeps_downstream_response() -> None:
    async def app(scope: Any, receive: Any, send: Any) -> None:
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
                "body": b"accepted",
                "more_body": False,
            }
        )

    middleware = make_upload_middleware(app, limit=10)

    messages, receive_count = asyncio.run(
        invoke(
            middleware,
            messages=make_request_messages(b"12345", b"67890"),
        )
    )

    assert response_status(messages) == 200
    assert response_body(messages) == b"accepted"
    assert receive_count == 2


def test_correlation_middleware_adds_request_id_to_upload_413() -> None:
    async def app(scope: Any, receive: Any, send: Any) -> None:
        await consume_request(receive)

    upload_middleware = make_upload_middleware(app, limit=10)
    middleware = RequestCorrelationMiddleware(upload_middleware)

    messages, _ = asyncio.run(
        invoke(
            middleware,
            messages=make_request_messages(b"12345678901"),
        )
    )

    assert response_status(messages) == 413

    headers = response_headers(messages)

    assert any(
        name.lower() == b"x-request-id" and value
        for name, value in headers
    )


def test_non_upload_path_passes_through_unchanged() -> None:
    app_called = False
    received_body: list[bytes] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        nonlocal app_called
        app_called = True

        body = await consume_request(receive)
        received_body.append(body)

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
                "body": b"passed through",
                "more_body": False,
            }
        )

    middleware = make_upload_middleware(app, limit=10)

    messages, _ = asyncio.run(
        invoke(
            middleware,
            scope=make_scope(path="/health"),
            messages=make_request_messages(
                b"this body exceeds the test limit"
            ),
        )
    )

    assert app_called is True
    assert received_body == [b"this body exceeds the test limit"]
    assert response_status(messages) == 200
    assert response_body(messages) == b"passed through"


def test_non_post_request_to_upload_path_passes_through() -> None:
    app_called = False

    async def app(scope: Any, receive: Any, send: Any) -> None:
        nonlocal app_called
        app_called = True

        await consume_request(receive)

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
                "body": b"passed through",
                "more_body": False,
            }
        )

    middleware = make_upload_middleware(app, limit=10)

    messages, _ = asyncio.run(
        invoke(
            middleware,
            scope=make_scope(method="PUT"),
            messages=make_request_messages(
                b"this body exceeds the test limit"
            ),
        )
    )

    assert app_called is True
    assert response_status(messages) == 200


def test_non_http_scope_passes_through() -> None:
    app_called = False
    received_scope: dict[str, Any] | None = None

    async def app(scope: Any, receive: Any, send: Any) -> None:
        nonlocal app_called, received_scope
        app_called = True
        received_scope = scope

    middleware = make_upload_middleware(app, limit=10)
    scope = make_scope(scope_type="lifespan")

    asyncio.run(
        invoke(
            middleware,
            scope=scope,
        )
    )

    assert app_called is True
    assert received_scope is scope


def test_app_factory_registers_upload_limit_and_preserves_order() -> None:
    settings = replace(
        Settings(),
        max_upload_request_bytes=12345,
        max_upload_file_bytes=10000,
    )

    app = create_app(settings)

    middleware_classes = [
        middleware.cls
        for middleware in app.user_middleware
    ]

    assert middleware_classes == [
        RequestCorrelationMiddleware,
        UploadRequestBodyLimitMiddleware,
        RequestBodyLimitMiddleware,
    ]

    upload_middleware = next(
        middleware
        for middleware in app.user_middleware
        if middleware.cls is UploadRequestBodyLimitMiddleware
    )

    assert upload_middleware.kwargs == {
        "max_upload_request_bytes": 12345,
    }
