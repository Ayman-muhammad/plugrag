"""Regression tests for OpenTelemetry partial-initialization cleanup."""

from __future__ import annotations

from threading import Thread
from unittest.mock import Mock

import pytest

from plugrag.observability.opentelemetry.manager import (
    OpenTelemetryManager,
)


def _run_startup_failure_with_cleanup(
    *,
    cleanup_kwargs: dict,
) -> tuple[BaseException | None, RuntimeError]:
    """
    Execute startup rollback in a worker thread.

    KeyboardInterrupt and SystemExit are captured inside the worker so
    pytest's main test runner is not interrupted.
    """

    startup_error = RuntimeError("original initialization failure")
    escaped_errors: list[BaseException] = []

    def worker() -> None:
        try:
            try:
                raise startup_error
            except BaseException:
                OpenTelemetryManager._shutdown_partial_resources(
                    **cleanup_kwargs,
                )
                raise
        except BaseException as exc:  # noqa: BLE001 - capture process-control exceptions in worker
            escaped_errors.append(exc)

    thread = Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout=5)

    assert not thread.is_alive(), "Cleanup worker did not terminate."

    escaped_error = escaped_errors[0] if escaped_errors else None

    return escaped_error, startup_error


class TestPartialInitializationCleanup:
    """Verify cleanup preserves startup failures and continues."""

    @pytest.mark.parametrize(
        "cleanup_exception",
        [
            KeyboardInterrupt("cleanup interrupted"),
            SystemExit("cleanup requested exit"),
        ],
    )
    def test_meter_provider_cleanup_does_not_mask_startup_failure(
        self,
        cleanup_exception: BaseException,
    ) -> None:
        meter_provider = Mock()
        meter_provider.shutdown.side_effect = cleanup_exception
        tracer_provider = Mock()

        escaped_error, startup_error = _run_startup_failure_with_cleanup(
            cleanup_kwargs={
                "tracer_provider": tracer_provider,
                "meter_provider": meter_provider,
                "span_processor": None,
                "span_processor_registered": False,
                "metric_reader": None,
                "span_exporter": None,
                "metric_exporter": None,
            },
        )

        assert escaped_error is startup_error
        meter_provider.shutdown.assert_called_once_with()
        tracer_provider.shutdown.assert_called_once_with()

    @pytest.mark.parametrize(
        "cleanup_exception",
        [
            KeyboardInterrupt("processor cleanup interrupted"),
            SystemExit("processor cleanup requested exit"),
        ],
    )
    def test_processor_cleanup_does_not_mask_startup_failure(
        self,
        cleanup_exception: BaseException,
    ) -> None:
        tracer_provider = Mock()
        span_processor = Mock()
        span_processor.shutdown.side_effect = cleanup_exception

        escaped_error, startup_error = _run_startup_failure_with_cleanup(
            cleanup_kwargs={
                "tracer_provider": tracer_provider,
                "meter_provider": None,
                "span_processor": span_processor,
                "span_processor_registered": False,
                "metric_reader": None,
                "span_exporter": None,
                "metric_exporter": None,
            },
        )

        assert escaped_error is startup_error
        tracer_provider.shutdown.assert_called_once_with()
        span_processor.shutdown.assert_called_once_with()

    @pytest.mark.parametrize(
        "cleanup_exception",
        [
            KeyboardInterrupt("reader cleanup interrupted"),
            SystemExit("reader cleanup requested exit"),
        ],
    )
    def test_metric_reader_cleanup_does_not_prevent_trace_cleanup(
        self,
        cleanup_exception: BaseException,
    ) -> None:
        metric_reader = Mock()
        metric_reader.shutdown.side_effect = cleanup_exception
        tracer_provider = Mock()

        escaped_error, startup_error = _run_startup_failure_with_cleanup(
            cleanup_kwargs={
                "tracer_provider": tracer_provider,
                "meter_provider": None,
                "span_processor": None,
                "span_processor_registered": False,
                "metric_reader": metric_reader,
                "span_exporter": None,
                "metric_exporter": None,
            },
        )

        assert escaped_error is startup_error
        metric_reader.shutdown.assert_called_once_with()
        tracer_provider.shutdown.assert_called_once_with()

    @pytest.mark.parametrize(
        "cleanup_exception",
        [
            KeyboardInterrupt("metric exporter cleanup interrupted"),
            SystemExit("metric exporter cleanup requested exit"),
        ],
    )
    def test_metric_exporter_cleanup_does_not_mask_startup_failure(
        self,
        cleanup_exception: BaseException,
    ) -> None:
        metric_exporter = Mock()
        metric_exporter.shutdown.side_effect = cleanup_exception
        tracer_provider = Mock()

        escaped_error, startup_error = _run_startup_failure_with_cleanup(
            cleanup_kwargs={
                "tracer_provider": tracer_provider,
                "meter_provider": None,
                "span_processor": None,
                "span_processor_registered": False,
                "metric_reader": None,
                "span_exporter": None,
                "metric_exporter": metric_exporter,
            },
        )

        assert escaped_error is startup_error
        metric_exporter.shutdown.assert_called_once_with()
        tracer_provider.shutdown.assert_called_once_with()

    @pytest.mark.parametrize(
        "cleanup_exception",
        [
            KeyboardInterrupt("span exporter cleanup interrupted"),
            SystemExit("span exporter cleanup requested exit"),
        ],
    )
    def test_span_exporter_cleanup_does_not_mask_startup_failure(
        self,
        cleanup_exception: BaseException,
    ) -> None:
        span_exporter = Mock()
        span_exporter.shutdown.side_effect = cleanup_exception
        tracer_provider = Mock()

        escaped_error, startup_error = _run_startup_failure_with_cleanup(
            cleanup_kwargs={
                "tracer_provider": tracer_provider,
                "meter_provider": None,
                "span_processor": None,
                "span_processor_registered": False,
                "metric_reader": None,
                "span_exporter": span_exporter,
                "metric_exporter": None,
            },
        )

        assert escaped_error is startup_error
        span_exporter.shutdown.assert_called_once_with()
        tracer_provider.shutdown.assert_called_once_with()
