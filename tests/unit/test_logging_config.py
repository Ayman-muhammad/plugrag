"""
Unit tests for PlugRAG logging configuration.

These tests verify:
    - Structured JSON output.
    - Explicit field allowlisting.
    - Log-level validation and filtering.
    - Idempotent handler and correlation-filter configuration.
    - Request-scoped correlation ID propagation.
    - Preservation of unrelated handlers and filters.
    - Handler stream, formatter, and level restoration.
    - Isolation from the process-wide root logger.
    - Removal of duplicate PlugRAG-owned handlers.

The fixture snapshots the global PlugRAG logger and all pre-existing
handler configuration. It restores that state after each test to
prevent cross-test contamination.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from io import StringIO

import pytest

from plugrag.observability.logging_config import (
    JsonFormatter,
    configure_logging,
)
from plugrag.observability.request_context import (
    get_correlation_id,
    reset_correlation_id,
    set_correlation_id,
)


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
        """
        Restore the handler's original configuration.

        Stream restoration uses direct assignment deliberately. This is
        test cleanup, not runtime reconfiguration: it avoids flushing a
        stream that may have been changed or closed by the test.
        """

        handler = self.handler

        if isinstance(handler, logging.StreamHandler):
            handler.stream = self.stream

        handler.setLevel(self.level)
        handler.setFormatter(self.formatter)
        handler.filters[:] = self.filters


@pytest.fixture
def isolated_plugrag_logger() -> Iterator[logging.Logger]:
    """
    Preserve and restore the global PlugRAG logger configuration.

    Python's logging module maintains named loggers globally. Tests
    therefore snapshot the logger and all pre-existing handler state.

    Handlers created during a test are detached and closed. Original
    handlers are restored without changing their streams, formatters,
    levels, or filters.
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
        yield logger

    finally:
        # Detach and close only handlers introduced by the test.
        for handler in logger.handlers[:]:
            if handler not in original_handlers:
                logger.removeHandler(handler)
                handler.close()

        # Restore the original handler collection and logger state.
        logger.handlers[:] = original_handlers
        logger.filters[:] = original_filters
        logger.setLevel(original_level)
        logger.propagate = original_propagate
        logger.disabled = original_disabled

        # Restore mutable configuration on pre-existing handlers.
        for snapshot in handler_snapshots:
            snapshot.restore()


class TestHandlerSnapshot:
    """Tests for test-isolation handler state restoration."""

    def test_restores_original_handler_configuration(self) -> None:
        original_stream = StringIO()
        replacement_stream = StringIO()

        original_formatter = logging.Formatter("%(message)s")
        replacement_formatter = logging.Formatter("%(levelname)s")

        handler = logging.StreamHandler(original_stream)
        handler.setLevel(logging.ERROR)
        handler.setFormatter(original_formatter)

        original_filter = logging.Filter("plugrag")
        replacement_filter = logging.Filter("other")

        handler.addFilter(original_filter)

        snapshot = HandlerSnapshot(handler)

        # Mutate all configuration captured by the snapshot.
        handler.setStream(replacement_stream)
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(replacement_formatter)
        handler.removeFilter(original_filter)
        handler.addFilter(replacement_filter)

        snapshot.restore()

        assert handler.stream is original_stream
        assert handler.level == logging.ERROR
        assert handler.formatter is original_formatter
        assert original_filter in handler.filters
        assert replacement_filter not in handler.filters

        handler.close()


class TestJsonFormatter:
    """Tests for structured JSON log serialization."""

    def test_formats_record_as_json(self) -> None:
        formatter = JsonFormatter()

        record = logging.LogRecord(
            name="plugrag.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=42,
            msg="Application started",
            args=(),
            exc_info=None,
        )

        payload = json.loads(formatter.format(record))

        assert payload == {
            "timestamp": payload["timestamp"],
            "level": "INFO",
            "logger": "plugrag.test",
            "message": "Application started",
            "correlation_id": None,
        }

        assert payload["timestamp"].endswith("Z")

    def test_includes_correlation_id_when_present(self) -> None:
        formatter = JsonFormatter()

        record = logging.LogRecord(
            name="plugrag.api",
            level=logging.WARNING,
            pathname=__file__,
            lineno=50,
            msg="Request processing warning",
            args=(),
            exc_info=None,
        )
        record.correlation_id = "request-123"

        payload = json.loads(formatter.format(record))

        assert payload["correlation_id"] == "request-123"

    def test_formats_percent_style_arguments(self) -> None:
        formatter = JsonFormatter()

        record = logging.LogRecord(
            name="plugrag.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=60,
            msg="Processed %d documents",
            args=(5,),
            exc_info=None,
        )

        payload = json.loads(formatter.format(record))

        assert payload["message"] == "Processed 5 documents"

    def test_preserves_unicode_messages(self) -> None:
        formatter = JsonFormatter()

        record = logging.LogRecord(
            name="plugrag.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=70,
            msg="Document processing completed — نجاح",
            args=(),
            exc_info=None,
        )

        formatted = formatter.format(record)

        assert "نجاح" in formatted

        payload = json.loads(formatted)

        assert payload["message"] == "Document processing completed — نجاح"

    def test_excludes_unapproved_extra_attributes(self) -> None:
        formatter = JsonFormatter()

        record = logging.LogRecord(
            name="plugrag.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=80,
            msg="Operation completed",
            args=(),
            exc_info=None,
        )
        record.secret = "sensitive-value"
        record.document_content = "private document"

        payload = json.loads(formatter.format(record))

        assert "secret" not in payload
        assert "document_content" not in payload

    def test_excludes_exception_details(self) -> None:
        formatter = JsonFormatter()

        try:
            raise RuntimeError("sensitive internal exception")
        except RuntimeError:
            import sys

            exception_info = sys.exc_info()

        record = logging.LogRecord(
            name="plugrag.test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=90,
            msg="Operation failed",
            args=(),
            exc_info=exception_info,
        )

        formatted = formatter.format(record)

        assert "sensitive internal exception" not in formatted

        payload = json.loads(formatted)

        assert payload["message"] == "Operation failed"


class TestConfigureLogging:
    """Tests for logger configuration and lifecycle."""

    @pytest.mark.parametrize(
        "log_level",
        [
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
            "CRITICAL",
            "debug",
            " info ",
        ],
    )
    def test_accepts_supported_log_levels(
        self,
        log_level: str,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        logger = configure_logging(
            log_level,
            stream=StringIO(),
        )

        assert logger is isolated_plugrag_logger

    @pytest.mark.parametrize(
        "log_level",
        [
            "",
            " ",
            "TRACE",
            "NOT_A_LEVEL",
        ],
    )
    def test_rejects_unsupported_log_levels(
        self,
        log_level: str,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        with pytest.raises(ValueError):
            configure_logging(log_level)

    def test_rejects_non_string_log_level(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        with pytest.raises(TypeError):
            configure_logging(123)  # type: ignore[arg-type]

    def test_configures_expected_logger_name(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        logger = configure_logging(
            "INFO",
            stream=StringIO(),
        )

        assert logger.name == "plugrag"
        assert logger.propagate is False
        assert logger.level == logging.INFO

    def test_adds_exactly_one_owned_handler(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        logger = isolated_plugrag_logger

        configure_logging("INFO", stream=StringIO())
        configure_logging("DEBUG", stream=StringIO())

        owned_handlers = [
            handler
            for handler in logger.handlers
            if handler.__class__.__name__ == "_PlugRAGStreamHandler"
        ]

        assert len(owned_handlers) == 1

    def test_reuses_existing_owned_handler(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        logger = isolated_plugrag_logger

        configure_logging("INFO", stream=StringIO())

        original_handler = next(
            handler
            for handler in logger.handlers
            if handler.__class__.__name__ == "_PlugRAGStreamHandler"
        )

        configure_logging("DEBUG", stream=StringIO())

        current_handler = next(
            handler
            for handler in logger.handlers
            if handler.__class__.__name__ == "_PlugRAGStreamHandler"
        )

        assert current_handler is original_handler
        assert current_handler.level == logging.DEBUG

    def test_reconfigures_existing_handler_stream(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        """Repeated configuration must direct output to the new stream."""

        first_output = StringIO()
        second_output = StringIO()

        logger = configure_logging("INFO", stream=first_output)
        original_handler = logger.handlers[0]

        configure_logging("DEBUG", stream=second_output)

        logger.info("Second stream receives this message")

        assert first_output.getvalue() == ""
        assert "Second stream receives this message" in second_output.getvalue()
        assert logger.handlers[0] is original_handler

    def test_preserves_unrelated_handlers(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        logger = isolated_plugrag_logger
        unrelated_handler = logging.NullHandler()

        logger.addHandler(unrelated_handler)

        configure_logging("INFO", stream=StringIO())

        assert unrelated_handler in logger.handlers

    def test_preserves_unrelated_handler_filters(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        """Configuration must not replace filters owned by other code."""

        logger = isolated_plugrag_logger
        unrelated_handler = logging.NullHandler()
        unrelated_filter = logging.Filter("plugrag")

        unrelated_handler.addFilter(unrelated_filter)
        logger.addHandler(unrelated_handler)

        configure_logging("INFO", stream=StringIO())

        assert unrelated_handler in logger.handlers
        assert unrelated_filter in unrelated_handler.filters

    def test_preserves_unrelated_root_logger_configuration(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        root_logger = logging.getLogger()

        original_level = root_logger.level
        original_propagate = root_logger.propagate
        original_handlers = root_logger.handlers[:]
        original_filters = root_logger.filters[:]

        configure_logging("WARNING", stream=StringIO())

        assert root_logger.level == original_level
        assert root_logger.propagate == original_propagate
        assert root_logger.handlers == original_handlers
        assert root_logger.filters == original_filters

    def test_removes_duplicate_owned_handlers(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        """Duplicate PlugRAG-owned handlers must not remain attached."""

        logger = isolated_plugrag_logger

        configure_logging("INFO", stream=StringIO())

        original_handler = next(
            handler
            for handler in logger.handlers
            if handler.__class__.__name__ == "_PlugRAGStreamHandler"
        )

        duplicate_handler = original_handler.__class__(StringIO())
        logger.addHandler(duplicate_handler)

        configure_logging("DEBUG", stream=StringIO())

        owned_handlers = [
            handler
            for handler in logger.handlers
            if handler.__class__.__name__ == "_PlugRAGStreamHandler"
        ]

        assert len(owned_handlers) == 1
        assert owned_handlers[0] is original_handler
        assert duplicate_handler not in logger.handlers

        # logging.StreamHandler.close() marks the handler closed but
        # deliberately does not close its caller-provided stream.
        assert duplicate_handler._closed is True

    def test_writes_structured_json_to_configured_stream(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        output = StringIO()

        logger = configure_logging(
            "INFO",
            stream=output,
        )

        logger.info("PlugRAG logging test")

        payload = json.loads(output.getvalue())

        assert payload["level"] == "INFO"
        assert payload["logger"] == "plugrag"
        assert payload["message"] == "PlugRAG logging test"
        assert payload["correlation_id"] is None

    def test_respects_configured_log_level(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        output = StringIO()

        logger = configure_logging(
            "WARNING",
            stream=output,
        )

        logger.info("This message should be filtered")
        logger.warning("This warning should be emitted")

        emitted_output = output.getvalue()

        assert "This message should be filtered" not in emitted_output
        assert "This warning should be emitted" in emitted_output

    def test_attaches_active_correlation_id_to_log_record(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        output = StringIO()
        logger = configure_logging("INFO", stream=output)

        token = set_correlation_id("request-123")

        try:
            logger.info("Request processing started")
        finally:
            reset_correlation_id(token)

        payload = json.loads(output.getvalue())

        assert payload["message"] == "Request processing started"
        assert payload["correlation_id"] == "request-123"

    def test_attaches_correlation_id_to_child_logger_records(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        output = StringIO()
        configure_logging("INFO", stream=output)

        child_logger = logging.getLogger("plugrag.api.query")
        token = set_correlation_id("child-request-456")

        try:
            child_logger.info("RAG query received")
        finally:
            reset_correlation_id(token)

        payload = json.loads(output.getvalue())

        assert payload["logger"] == "plugrag.api.query"
        assert payload["correlation_id"] == "child-request-456"

    def test_uses_none_when_no_request_context_exists(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        output = StringIO()
        logger = configure_logging("INFO", stream=output)

        assert get_correlation_id() is None

        logger.info("Background operation completed")

        payload = json.loads(output.getvalue())

        assert payload["correlation_id"] is None

    def test_correlation_filter_registration_is_idempotent(
        self,
        isolated_plugrag_logger: logging.Logger,
    ) -> None:
        logger = isolated_plugrag_logger

        configure_logging("INFO", stream=StringIO())
        configure_logging("DEBUG", stream=StringIO())
        configure_logging("WARNING", stream=StringIO())

        owned_handler = next(
            handler
            for handler in logger.handlers
            if handler.__class__.__name__ == "_PlugRAGStreamHandler"
        )

        correlation_filters = [
            log_filter
            for log_filter in owned_handler.filters
            if log_filter.__class__.__name__ == "_CorrelationIdFilter"
        ]

        assert len(correlation_filters) == 1
