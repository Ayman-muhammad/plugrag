"""Tests for failure isolation in the OpenTelemetry logging boundary."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from plugrag.observability.opentelemetry import manager


def test_telemetry_failure_logger_does_not_propagate_handler_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A broken logging handler must not affect application execution.

    Logging is itself an observability dependency. If it fails while
    reporting a telemetry error, that secondary failure must be contained.
    """

    warning = Mock(
        side_effect=RuntimeError("simulated logging handler failure")
    )

    monkeypatch.setattr(manager.logger, "warning", warning)

    # The helper must return normally despite the logger raising.
    manager._log_telemetry_failure("span_activation")

    warning.assert_called_once_with(
        "OpenTelemetry operation failed: %s",
        "span_activation",
    )


def test_telemetry_failure_logger_does_not_swallow_process_control_signals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Normal telemetry isolation must not swallow BaseException signals.

    KeyboardInterrupt and SystemExit are process-control signals, not
    ordinary logging failures, and must remain observable to the caller.
    """

    warning = Mock(side_effect=KeyboardInterrupt)

    monkeypatch.setattr(manager.logger, "warning", warning)

    with pytest.raises(KeyboardInterrupt):
        manager._log_telemetry_failure("span_activation")