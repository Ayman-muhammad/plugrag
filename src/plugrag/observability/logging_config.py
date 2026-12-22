"""
Centralized logging configuration for PlugRAG.

The observability layer owns logging format and configuration.

Architectural boundaries:
    - Uses only Python standard-library modules plus PlugRAG's
      lightweight request-context abstraction.
    - Does not configure logging during module import.
    - Does not modify the process-wide root logger.
    - Configures only the PlugRAG logger hierarchy.
    - Produces structured JSON records suitable for log aggregation.
    - Includes only explicitly approved log fields.
    - Does not automatically serialize exception tracebacks or
      arbitrary LogRecord attributes.

Correlation:
    A handler-level filter attaches the active request correlation ID
    to every PlugRAG log record, including records from child loggers.
    The value is read when the record is emitted, preserving
    ContextVar-based request isolation.

Security:
    Log messages must not contain prompts, document contents,
    generated answers, credentials, authorization headers, or
    other sensitive request data.

    The formatter deliberately excludes arbitrary `extra` fields
    and exception details. This is defense in depth, not a
    replacement for safe logging practices at call sites.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from logging import LogRecord
from typing import TextIO

from plugrag.observability.request_context import get_correlation_id

_SUPPORTED_LOG_LEVELS = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)

_LOGGER_NAME = "plugrag"


class _CorrelationIdFilter(logging.Filter):
    """
    Attach the active request correlation ID to each log record.

    The filter reads the ContextVar at emission time instead of
    capturing a value during logger configuration. This ensures that
    records emitted by concurrent requests receive their own IDs.

    Records emitted outside a request context receive None.
    """

    def filter(self, record: LogRecord) -> bool:
        """Attach the current correlation ID and allow the record."""

        record.correlation_id = get_correlation_id()
        return True


class JsonFormatter(logging.Formatter):
    """
    Serialize approved log metadata as one JSON object per line.

    Only explicitly selected fields are emitted. Arbitrary record
    attributes and exception information are intentionally excluded
    to reduce accidental disclosure of sensitive information.
    """

    def format(self, record: LogRecord) -> str:
        """Return a JSON-encoded representation of a log record."""

        timestamp = (
            datetime.fromtimestamp(record.created, tz=UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )

        payload = {
            "timestamp": timestamp,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": getattr(
                record,
                "correlation_id",
                None,
            ),
        }

        return json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        )


class _PlugRAGStreamHandler(logging.StreamHandler[TextIO]):
    """
    Identify handlers owned by PlugRAG's logging configuration.

    This allows repeated configuration calls to update the existing
    handler without accumulating duplicate output handlers or
    removing handlers owned by another application.
    """


def _ensure_correlation_filter(
    handler: logging.Handler,
) -> None:
    """
    Ensure exactly one PlugRAG correlation filter is attached.

    Existing unrelated handler filters are preserved. Duplicate
    PlugRAG correlation filters are removed to keep configuration
    idempotent.
    """

    correlation_filters = [
        log_filter
        for log_filter in handler.filters
        if isinstance(log_filter, _CorrelationIdFilter)
    ]

    if correlation_filters:
        for duplicate in correlation_filters[1:]:
            handler.removeFilter(duplicate)
        return

    handler.addFilter(_CorrelationIdFilter())


def configure_logging(
    log_level: str,
    *,
    stream: TextIO | None = None,
) -> logging.Logger:
    """
    Configure and return PlugRAG's dedicated logger.

    Configuration is idempotent:
        - Repeated calls reuse the existing PlugRAG stream handler.
        - The handler's formatter, stream, and level are refreshed.
        - Exactly one correlation filter is maintained on the owned
          handler.
        - Duplicate PlugRAG-owned handlers are removed.
        - Unrelated handlers and the root logger remain untouched.

    Args:
        log_level:
            One of DEBUG, INFO, WARNING, ERROR, or CRITICAL.
            Matching is case-insensitive.

        stream:
            Optional output stream, primarily useful for isolated
            testing or controlled embedding environments.
            Defaults to stderr.

    Returns:
        The configured `plugrag` logger.

    Raises:
        TypeError:
            If log_level is not a string.

        ValueError:
            If log_level is empty or unsupported.
    """

    if not isinstance(log_level, str):
        raise TypeError("log_level must be a string.")

    normalized_level = log_level.strip().upper()

    if not normalized_level:
        raise ValueError("log_level must not be empty.")

    if normalized_level not in _SUPPORTED_LOG_LEVELS:
        raise ValueError(
            "log_level must be one of: "
            + ", ".join(sorted(_SUPPORTED_LOG_LEVELS))
        )

    numeric_level = logging.getLevelNamesMapping()[normalized_level]

    logger = logging.getLogger(_LOGGER_NAME)

    # Prevent records from being emitted a second time by ancestor
    # loggers. PlugRAG owns its dedicated output configuration.
    logger.propagate = False
    logger.setLevel(numeric_level)

    target_stream = sys.stderr if stream is None else stream

    owned_handlers = [
        handler
        for handler in logger.handlers
        if isinstance(handler, _PlugRAGStreamHandler)
    ]

    if owned_handlers:
        handler = owned_handlers[0]

        # Remove duplicate handlers created by previous or external
        # configuration attempts, but preserve unrelated handlers.
        for duplicate in owned_handlers[1:]:
            logger.removeHandler(duplicate)
            duplicate.close()

        handler.setStream(target_stream)

    else:
        handler = _PlugRAGStreamHandler(target_stream)
        logger.addHandler(handler)

    handler.setLevel(numeric_level)
    handler.setFormatter(JsonFormatter())

    # Handler-level filtering also covers records from child loggers
    # such as plugrag.api and plugrag.infrastructure.
    _ensure_correlation_filter(handler)

    return logger


__all__ = [
    "JsonFormatter",
    "configure_logging",
]
