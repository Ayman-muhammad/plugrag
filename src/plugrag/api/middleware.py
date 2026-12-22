"""
ASGI middleware for PlugRAG request correlation.

The middleware establishes a validated request correlation identifier
for every HTTP request and propagates it through the observability
ContextVar.

Responsibilities:
    - Accept a valid X-Request-ID supplied by the caller.
    - Generate a UUID4 when the header is missing or invalid.
    - Store the effective identifier in request-scoped context.
    - Return the effective identifier in the response headers.
    - Restore the previous context even when downstream processing fails.

Security:
    - External identifiers are restricted to a bounded ASCII character
      set and maximum length.
    - Multiple X-Request-ID headers are treated as invalid.
    - Request and response bodies are never inspected or logged.

Implementation:
    Pure ASGI middleware is used instead of BaseHTTPMiddleware to
    preserve streaming behavior and explicit control over the ASGI
    response lifecycle.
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
_MAX_REQUEST_ID_LENGTH = 128

# Restrict externally supplied identifiers to a predictable ASCII
# character set. This prevents control characters and header injection.
_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")


class RequestCorrelationMiddleware:
    """
    Establish and propagate a correlation identifier for HTTP requests.

    The middleware does not modify application state or construct
    application services. It operates exclusively at the ASGI boundary.

    Non-HTTP scopes are passed through unchanged.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Initialize the middleware with a downstream ASGI application."""

        self.app = app

    @staticmethod
    def _resolve_request_id(headers: list[tuple[bytes, bytes]]) -> str:
        """
        Resolve a safe request identifier from incoming ASGI headers.

        Exactly one valid X-Request-ID header is accepted. Missing,
        duplicated, oversized, non-ASCII, or malformed values result
        in a newly generated UUID4.
        """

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
            """
            Attach the effective request identifier to response headers.

            Existing X-Request-ID response headers are replaced so the
            client receives exactly one authoritative identifier.
            """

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
            # Restore the previous context even if downstream processing
            # raises or response streaming is interrupted.
            reset_correlation_id(context_token)


__all__ = ["RequestCorrelationMiddleware"]