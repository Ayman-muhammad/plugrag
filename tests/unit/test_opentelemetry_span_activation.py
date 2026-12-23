"""Regression tests for OpenTelemetry span context activation."""

from __future__ import annotations

from unittest.mock import MagicMock

from plugrag.observability.opentelemetry.manager import (
    _OpenTelemetrySpan,
)


def test_failed_span_activation_does_not_finalize_context() -> None:
    """Do not exit an underlying context that failed to enter."""

    context_manager = MagicMock(name="span_context_manager")
    context_manager.__enter__.side_effect = RuntimeError(
        "simulated span activation failure"
    )

    span = _OpenTelemetrySpan(context_manager)

    # Activation failures are isolated from the application.
    assert span.__enter__() is span

    # Finalization must not invoke the underlying context manager because
    # its __enter__ method never completed successfully.
    assert span.__exit__(None, None, None) is False

    context_manager.__enter__.assert_called_once_with()
    context_manager.__exit__.assert_not_called()
