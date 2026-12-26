"""
ASGI middleware for PlugRAG request-boundary protections.

RequestCorrelationMiddleware establishes a validated request correlation
identifier for every HTTP request and propagates it through the
observability ContextVar.

RequestBodyLimitMiddleware enforces a bounded HTTP request-body size
before passing a request to the application.

Both middleware classes are pure ASGI middleware. Non-HTTP scopes are
passed through unchanged.
"""

from __future__ import annotations

import re
from uuid import uuid4

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from plugrag.observability.request_context import (
    reset_correlation_id,
    set_correlation_id,
)

_REQUEST_ID_HEADER = b"x-request-id"
_CONTENT_LENGTH_HEADER = b"content-length"
_MAX_REQUEST_ID_LENGTH = 128

DEFAULT_MAX_REQUEST_BODY_BYTES = 1024 * 1024

_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")
_CONTENT_LENGTH_PATTERN = re.compile(rb"[0-9]+\Z")

_TOO_LARGE_RESPONSE_BODY = b'{"detail":"Request body too large."}'


class RequestBodyLimitMiddleware:
    """
    Enforce a maximum size for incoming HTTP request bodies.

    A valid Content-Length header is checked before reading the body.
    The actual received body is also counted, so missing or inaccurate
    Content-Length headers cannot bypass the limit.

    The body is buffered only up to the configured limit. The downstream
    application receives the validated body as one complete http.request
    message.

    This middleware is intended for PlugRAG's small JSON API requests,
    not streaming uploads.

    Non-HTTP scopes are passed through unchanged.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_request_body_bytes: int = DEFAULT_MAX_REQUEST_BODY_BYTES,
    ) -> None:
        """Initialize the middleware with a positive body-size limit."""

        if (
            isinstance(max_request_body_bytes, bool)
            or not isinstance(max_request_body_bytes, int)
            or max_request_body_bytes <= 0
        ):
            raise ValueError(
                "max_request_body_bytes must be a positive integer."
            )

        self.app = app
        self.max_request_body_bytes = max_request_body_bytes

    def _declared_body_is_too_large(
        self,
        headers: list[tuple[bytes, bytes]],
    ) -> bool:
        """
        Check a single syntactically valid Content-Length header.

        Invalid or duplicated values are not trusted for early rejection.
        The actual received body remains subject to the enforced limit.

        Decimal strings are compared by length and lexicographically
        rather than converted to int, avoiding excessively large integer
        conversions from untrusted headers.
        """

        values = [
            value
            for name, value in headers
            if name.lower() == _CONTENT_LENGTH_HEADER
        ]

        if len(values) != 1:
            return False

        raw_value = values[0]

        if not _CONTENT_LENGTH_PATTERN.fullmatch(raw_value):
            return False

        normalized_value = raw_value.lstrip(b"0") or b"0"
        limit_value = str(self.max_request_body_bytes).encode("ascii")

        if len(normalized_value) != len(limit_value):
            return len(normalized_value) > len(limit_value)

        return normalized_value > limit_value

    @staticmethod
    async def _send_too_large(send: Send) -> None:
        """Send a minimal 413 response without exposing request contents."""

        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (
                        b"content-length",
                        str(len(_TOO_LARGE_RESPONSE_BODY)).encode("ascii"),
                    ),
                    (b"cache-control", b"no-store"),
                ],
            }
        )

        await send(
            {
                "type": "http.response.body",
                "body": _TOO_LARGE_RESPONSE_BODY,
                "more_body": False,
            }
        )

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        """Validate and buffer an HTTP body before invoking the app."""

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = scope.get("headers", [])

        # Reject obviously oversized requests without reading their bodies.
        if self._declared_body_is_too_large(headers):
            await self._send_too_large(send)
            return

        body_chunks: list[bytes] = []
        total_body_bytes = 0

        while True:
            message = await receive()
            message_type = message["type"]

            if message_type == "http.disconnect":
                # Do not invoke the application with a partial body.
                return

            if message_type != "http.request":
                # ASGI HTTP request bodies are delivered as http.request
                # messages. Unexpected messages are not treated as body data.
                return

            body_chunk = message.get("body", b"")
            total_body_bytes += len(body_chunk)

            if total_body_bytes > self.max_request_body_bytes:
                await self._send_too_large(send)
                return

            if body_chunk:
                body_chunks.append(body_chunk)

            if not message.get("more_body", False):
                break

        buffered_body = b"".join(body_chunks)
        buffered_message: Message = {
            "type": "http.request",
            "body": buffered_body,
            "more_body": False,
        }

        buffered_message_pending = True

        async def receive_buffered() -> Message:
            """
            Replay the validated body, then delegate future receives.

            The downstream application receives the complete request body
            exactly once. Subsequent receive calls use the original ASGI
            receive callable.
            """

            nonlocal buffered_message_pending

            if buffered_message_pending:
                buffered_message_pending = False
                return buffered_message

            return await receive()

        await self.app(scope, receive_buffered, send)


class RequestCorrelationMiddleware:
    """
    Establish and propagate a correlation identifier for HTTP requests.

    Exactly one valid X-Request-ID header is accepted. Missing,
    duplicated, oversized, non-ASCII, or malformed values result in
    a newly generated UUID4.

    Existing response X-Request-ID headers are replaced with the
    effective request identifier.

    The previous ContextVar value is restored even if downstream
    processing or response sending fails.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Initialize the middleware with a downstream ASGI application."""

        self.app = app

    @staticmethod
    def _resolve_request_id(headers: list[tuple[bytes, bytes]]) -> str:
        """Resolve a safe request identifier from incoming ASGI headers."""

        supplied_values = [
            value
            for name, value in headers
            if name.lower() == _REQUEST_ID_HEADER
        ]

        if len(supplied_values) == 1:
            raw_value = supplied_values[0]

            if len(raw_value) <= _MAX_REQUEST_ID_LENGTH:
                try:
                    candidate = raw_value.decode("ascii")
                except UnicodeDecodeError:
                    candidate = ""
                else:
                    if _REQUEST_ID_PATTERN.fullmatch(candidate):
                        return candidate

        return str(uuid4())

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        """Process an ASGI request within a correlation context."""

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = self._resolve_request_id(scope.get("headers", []))
        context_token = set_correlation_id(request_id)

        async def send_with_request_id(message: Message) -> None:
            """Attach the effective request ID to response headers."""

            if message["type"] == "http.response.start":
                response_headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != _REQUEST_ID_HEADER
                ]

                response_headers.append(
                    (_REQUEST_ID_HEADER, request_id.encode("ascii"))
                )

                message = {
                    **message,
                    "headers": response_headers,
                }

            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            reset_correlation_id(context_token)


__all__ = [
    "DEFAULT_MAX_REQUEST_BODY_BYTES",
    "RequestBodyLimitMiddleware",
    "RequestCorrelationMiddleware",
]
