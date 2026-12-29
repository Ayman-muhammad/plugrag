"""
ASGI middleware for PlugRAG request-boundary protections.

RequestCorrelationMiddleware establishes a validated request correlation
identifier for every HTTP request and propagates it through the
observability ContextVar.

RequestBodyLimitMiddleware enforces a bounded HTTP request-body size
for ordinary API requests.

UploadRequestBodyLimitMiddleware enforces a separate request-body limit
for document uploads while streaming the request body to the application.
It does not buffer upload request bodies.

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

UPLOAD_REQUEST_METHOD = "POST"
UPLOAD_REQUEST_PATH = "/v1/documents"

DEFAULT_MAX_REQUEST_BODY_BYTES = 1024 * 1024

_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")
_CONTENT_LENGTH_PATTERN = re.compile(rb"[0-9]+\Z")

_TOO_LARGE_RESPONSE_BODY = b'{"detail":"Request body too large."}'


def _declared_body_exceeds_limit(
    headers: list[tuple[bytes, bytes]],
    *,
    limit_bytes: int,
) -> bool:
    """
    Check a single syntactically valid Content-Length header.

    Invalid or duplicated values are not trusted for early rejection.
    The actual received body remains subject to the enforced limit.

    Decimal strings are compared by length and lexicographically rather
    than converted to int, avoiding excessively large integer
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
    limit_value = str(limit_bytes).encode("ascii")

    if len(normalized_value) != len(limit_value):
        return len(normalized_value) > len(limit_value)

    return normalized_value > limit_value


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


def _is_upload_request(scope: Scope) -> bool:
    """Return whether the request targets the document-upload endpoint."""

    return (
        scope.get("type") == "http"
        and scope.get("method") == UPLOAD_REQUEST_METHOD
        and scope.get("path") == UPLOAD_REQUEST_PATH
    )


class RequestBodyLimitMiddleware:
    """
    Enforce a maximum size for ordinary HTTP request bodies.

    A valid Content-Length header is checked before reading the body.
    The actual received body is also counted, so missing or inaccurate
    Content-Length headers cannot bypass the limit.

    The body is buffered only up to the configured limit. The downstream
    application receives the validated body as one complete http.request
    message.

    Document uploads are deliberately bypassed because they have their
    own streaming request-body limit middleware.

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
        """Check whether a valid declared body length exceeds the limit."""

        return _declared_body_exceeds_limit(
            headers,
            limit_bytes=self.max_request_body_bytes,
        )

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        """Validate and buffer an ordinary HTTP body before invoking the app."""

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Uploads are handled by UploadRequestBodyLimitMiddleware.
        # They must not be buffered or subjected to the ordinary 1 MiB limit.
        if _is_upload_request(scope):
            await self.app(scope, receive, send)
            return

        headers = scope.get("headers", [])

        if self._declared_body_is_too_large(headers):
            await _send_too_large(send)
            return

        body_chunks: list[bytes] = []
        total_body_bytes = 0

        while True:
            message = await receive()
            message_type = message["type"]

            if message_type == "http.disconnect":
                return

            if message_type != "http.request":
                return

            body_chunk = message.get("body", b"")
            total_body_bytes += len(body_chunk)

            if total_body_bytes > self.max_request_body_bytes:
                await _send_too_large(send)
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
            """Replay the validated body, then delegate future receives."""

            nonlocal buffered_message_pending

            if buffered_message_pending:
                buffered_message_pending = False
                return buffered_message

            return await receive()

        await self.app(scope, receive_buffered, send)


class UploadRequestBodyLimitMiddleware:
    """
    Enforce a request-body limit for document uploads without buffering.

    A valid Content-Length header is checked before invoking the app.
    The actual size is counted as the downstream application consumes
    request-body messages.

    If the actual body exceeds the limit, the middleware signals a
    disconnect to downstream processing and replaces its response with
    a canonical HTTP 413 response.

    If downstream processing returns before consuming the complete
    request, the middleware drains the remaining request body and
    continues counting it. This prevents an application that returns
    early from bypassing the request-size limit.

    Downstream response messages are held until the complete request
    body has been checked. This allows the middleware to replace a
    downstream response if an oversized body is detected.

    Non-upload HTTP requests and non-HTTP scopes pass through unchanged.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_upload_request_bytes: int,
    ) -> None:
        """Initialize the middleware with a positive upload-size limit."""

        if (
            isinstance(max_upload_request_bytes, bool)
            or not isinstance(max_upload_request_bytes, int)
            or max_upload_request_bytes <= 0
        ):
            raise ValueError(
                "max_upload_request_bytes must be a positive integer."
            )

        self.app = app
        self.max_upload_request_bytes = max_upload_request_bytes

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        """Stream and count upload bytes before releasing the response."""

        if scope["type"] != "http" or not _is_upload_request(scope):
            await self.app(scope, receive, send)
            return

        headers = scope.get("headers", [])

        # Reject an obviously oversized upload before reading any body data.
        if _declared_body_exceeds_limit(
            headers,
            limit_bytes=self.max_upload_request_bytes,
        ):
            await _send_too_large(send)
            return

        total_body_bytes = 0
        body_too_large = False
        request_finished = False
        response_messages: list[Message] = []

        async def receive_counted() -> Message:
            """
            Count actual request bytes without retaining body chunks.

            Once the limit is exceeded, downstream processing receives
            http.disconnect rather than the oversized request message.
            Subsequent receive calls continue to receive disconnect.
            """

            nonlocal total_body_bytes
            nonlocal body_too_large
            nonlocal request_finished

            if body_too_large or request_finished:
                return {"type": "http.disconnect"}

            message = await receive()

            if message["type"] == "http.disconnect":
                request_finished = True
                return message

            if message["type"] != "http.request":
                return message

            body_chunk = message.get("body", b"")
            total_body_bytes += len(body_chunk)

            if total_body_bytes > self.max_upload_request_bytes:
                body_too_large = True
                return {"type": "http.disconnect"}

            if not message.get("more_body", False):
                request_finished = True

            return message

        async def capture_response(message: Message) -> None:
            """Hold downstream responses until body validation completes."""

            response_messages.append(message)

        try:
            await self.app(
                scope,
                receive_counted,
                capture_response,
            )
        except BaseException:
            if not body_too_large:
                raise

        # Downstream applications and multipart parsers are not required
        # to consume the entire request body before returning. Drain any
        # remaining bytes through the same counter before releasing their
        # response. No request-body chunks are retained by this middleware.
        while not body_too_large and not request_finished:
            await receive_counted()

        if body_too_large:
            await _send_too_large(send)
            return

        for message in response_messages:
            await send(message)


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
    "UPLOAD_REQUEST_METHOD",
    "UPLOAD_REQUEST_PATH",
    "RequestBodyLimitMiddleware",
    "RequestCorrelationMiddleware",
    "UploadRequestBodyLimitMiddleware",
]
