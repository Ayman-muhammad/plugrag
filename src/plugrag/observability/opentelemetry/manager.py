"""
Application-scoped OpenTelemetry implementation for PlugRAG.

This module adapts the framework-independent Telemetry contract to the
OpenTelemetry SDK.

Architectural guarantees:
    - OpenTelemetry dependencies are imported lazily during initialization.
    - Providers are owned by this manager; global providers are never changed.
    - Each manager has independent tracing and metric resources.
    - Initialization and shutdown are explicit and thread-safe.
    - Partial initialization is rolled back on failure.
    - Both providers receive a shutdown attempt, even if one fails.
    - Automatic exception recording is disabled for application spans.
    - Telemetry recording failures never propagate into application work.
    - Metric attributes use only bounded PlugRAG enum values.
    - Sensitive application data and raw exception messages are not recorded.

The configured OTLP endpoint is treated as a base URL. Signal-specific paths
are appended while preserving any configured reverse-proxy path.
"""

from __future__ import annotations

import logging
import math
from threading import RLock
from types import TracebackType
from typing import Any
from urllib.parse import urlsplit

from plugrag.application.generation.rag_execution_status import (
    RAGExecutionStatus,
)
from plugrag.application.generation.rag_failure_stage import (
    RAGFailureStage,
)
from plugrag.observability.telemetry import (
    Telemetry,
    TelemetryOutcome,
    TelemetrySpan,
)

logger = logging.getLogger("plugrag.observability.opentelemetry")


def _log_telemetry_failure(operation: str) -> None:
    """
    Safely log a telemetry failure without exposing exception details.

    Logging is part of the observability boundary. A failing logging
    handler must not propagate into application execution.

    Only a fixed operation label is included. Exception messages, endpoint
    values, credentials, and application data are deliberately excluded.
    """

    try:
        logger.warning(
            "OpenTelemetry operation failed: %s",
            operation,
        )
    except Exception:  # noqa: BLE001, S110 - logging must not break application work
        pass


def _log_partial_cleanup_failure(operation: str) -> None:
    """
    Safely log a partial-cleanup failure without interrupting rollback.

    During transactional initialization, preserving the original startup
    exception takes priority over reporting cleanup failures. Even a
    misbehaving logging handler must not interrupt subsequent cleanup.
    """

    try:
        _log_telemetry_failure(operation)
    except BaseException:  # noqa: BLE001, S110 - rollback must continue
        pass


def _build_signal_endpoint(base_endpoint: str, signal: str) -> str:
    """
    Validate an OTLP base URL and append its signal-specific HTTP path.

    Validation is deliberately strict because the endpoint is infrastructure
    configuration. Whitespace and control characters must be percent-encoded
    when they are genuinely required in a URL component.

    Args:
        base_endpoint: OTLP collector base URL.
        signal: Either ``traces`` or ``metrics``.

    Returns:
        A full signal-specific OTLP HTTP endpoint.

    Raises:
        ValueError: If the endpoint or signal is invalid.
    """

    if signal not in {"traces", "metrics"}:
        raise ValueError("Unsupported OTLP signal.")

    if not isinstance(base_endpoint, str) or not base_endpoint:
        raise ValueError("A valid absolute OTLP HTTP(S) base URL is required.")

    if any(
        character.isspace()
        or ord(character) < 32
        or ord(character) == 127
        for character in base_endpoint
    ):
        raise ValueError(
            "OTLP endpoint must not contain whitespace or control characters."
        )

    try:
        parsed = urlsplit(base_endpoint)
        hostname = parsed.hostname
        port = parsed.port

    except ValueError as exc:
        raise ValueError(
            "A valid absolute OTLP HTTP(S) base URL is required."
        ) from exc

    empty_port = parsed.netloc.endswith(":")

    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not parsed.netloc
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or empty_port
    ):
        raise ValueError(
            "A valid absolute OTLP HTTP(S) base URL is required."
        )

    _ = port

    base_path = parsed.path.rstrip("/")
    signal_path = f"{base_path}/v1/{signal}"

    return parsed._replace(path=signal_path).geturl()


def _valid_duration(duration_ms: float) -> bool:
    """Return whether a measurement is a finite, non-negative duration."""

    if (
        isinstance(duration_ms, bool)
        or not isinstance(duration_ms, (int, float))
    ):
        return False

    try:
        return math.isfinite(duration_ms) and duration_ms >= 0
    except (OverflowError, TypeError, ValueError):
        return False


class _OpenTelemetrySpan:
    """
    Failure-isolated adapter around an OpenTelemetry span context manager.

    The adapter exposes only the application-facing TelemetrySpan contract.
    It deliberately avoids exposing the underlying SDK span to application
    services.

    The entered state is tracked independently of the returned SDK span.
    This ensures that a successful context-manager entry is always paired
    with at most one exit attempt, while failed activation is never followed
    by an unmatched exit call.
    """

    __slots__ = ("_context_manager", "_entered", "_span")

    def __init__(self, context_manager: Any | None) -> None:
        self._context_manager = context_manager
        self._entered = False
        self._span: Any | None = None

    def __enter__(self) -> TelemetrySpan:
        """Activate the underlying span without affecting application work."""

        if self._context_manager is not None and not self._entered:
            try:
                span = self._context_manager.__enter__()
                self._span = span
                self._entered = True
            except Exception:  # noqa: BLE001 - telemetry must be non-fatal
                self._span = None
                self._entered = False
                _log_telemetry_failure("span_activation")

        return self

    def set_outcome(self, outcome: TelemetryOutcome) -> None:
        """Record a predefined outcome without allowing telemetry errors out."""

        if self._span is None or not isinstance(outcome, TelemetryOutcome):
            return

        try:
            from opentelemetry.trace import Status, StatusCode

            self._span.set_attribute("plugrag.outcome", outcome.value)

            if outcome is TelemetryOutcome.FAILED:
                self._span.set_status(Status(StatusCode.ERROR))
            elif outcome is TelemetryOutcome.COMPLETED:
                self._span.set_status(Status(StatusCode.OK))

        except Exception:  # noqa: BLE001 - telemetry must be non-fatal
            _log_telemetry_failure("span_outcome_recording")

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        """
        End the underlying span without suppressing application exceptions.

        Exception objects and messages are deliberately not inspected.
        The underlying context manager is exited only after successful entry,
        and the exit attempt is made at most once.
        """

        if self._context_manager is not None and self._entered:
            # Clear the state before calling external telemetry code. Even if
            # finalization fails, this wrapper must not attempt a second exit.
            self._entered = False

            try:
                self._context_manager.__exit__(
                    exc_type,
                    exc_value,
                    traceback,
                )
            except Exception:  # noqa: BLE001 - preserve application outcome
                _log_telemetry_failure("span_finalization")

        self._span = None
        return False


class OpenTelemetryManager(Telemetry):
    """
    Application-scoped OpenTelemetry implementation of PlugRAG telemetry.

    Construct one manager per application instance. The manager does not
    register global OpenTelemetry providers and does not initialize itself
    during construction.

    Lifecycle:
        manager = OpenTelemetryManager(
            service_name="PlugRAG",
            otlp_endpoint="http://localhost:4318",
        )
        manager.initialize()

        # Inject manager through the Telemetry protocol.

        manager.shutdown()

    ``initialize`` is idempotent while the manager is active.
    ``shutdown`` is idempotent and permanently closes that manager instance.
    """

    __slots__ = (
        "_initialized",
        "_lock",
        "_meter_provider",
        "_otlp_endpoint",
        "_rag_duration",
        "_rag_executions",
        "_service_name",
        "_shutdown",
        "_stage_duration",
        "_stage_executions",
        "_tracer",
        "_tracer_provider",
    )

    def __init__(
        self,
        *,
        service_name: str,
        otlp_endpoint: str,
    ) -> None:
        if not isinstance(service_name, str) or not service_name.strip():
            raise ValueError("service_name must be a non-empty string.")

        if service_name != service_name.strip():
            raise ValueError(
                "service_name must not contain surrounding whitespace."
            )

        if not isinstance(otlp_endpoint, str) or not otlp_endpoint.strip():
            raise ValueError("otlp_endpoint must be a non-empty string.")

        if otlp_endpoint != otlp_endpoint.strip():
            raise ValueError(
                "otlp_endpoint must not contain surrounding whitespace."
            )

        _build_signal_endpoint(otlp_endpoint, "traces")

        self._service_name = service_name
        self._otlp_endpoint = otlp_endpoint

        self._lock = RLock()
        self._initialized = False
        self._shutdown = False

        self._tracer_provider: Any | None = None
        self._meter_provider: Any | None = None
        self._tracer: Any | None = None

        self._rag_executions: Any | None = None
        self._rag_duration: Any | None = None
        self._stage_executions: Any | None = None
        self._stage_duration: Any | None = None

    @property
    def initialized(self) -> bool:
        """Whether this manager has completed initialization."""

        with self._lock:
            return self._initialized and not self._shutdown

    def initialize(self) -> None:
        """
        Construct application-scoped SDK providers and OTLP exporters.

        Initialization is transactional. If any resource fails to construct,
        already-created resources are shut down before the original exception
        is re-raised.

        Raises:
            RuntimeError: If this manager has already been shut down.
            Exception: If an SDK resource cannot be initialized.
        """

        with self._lock:
            if self._shutdown:
                raise RuntimeError(
                    "A shut-down OpenTelemetryManager cannot be reinitialized."
                )

            if self._initialized:
                return

            span_exporter: Any | None = None
            metric_exporter: Any | None = None
            span_processor: Any | None = None
            metric_reader: Any | None = None
            tracer_provider: Any | None = None
            meter_provider: Any | None = None

            span_processor_registered = False

            try:
                from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
                    OTLPMetricExporter,
                )
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )
                from opentelemetry.sdk.metrics import MeterProvider
                from opentelemetry.sdk.metrics.export import (
                    PeriodicExportingMetricReader,
                )
                from opentelemetry.sdk.resources import Resource
                from opentelemetry.sdk.trace import TracerProvider
                from opentelemetry.sdk.trace.export import BatchSpanProcessor

                resource = Resource.create(
                    {"service.name": self._service_name}
                )

                span_exporter = OTLPSpanExporter(
                    endpoint=_build_signal_endpoint(
                        self._otlp_endpoint,
                        "traces",
                    )
                )

                metric_exporter = OTLPMetricExporter(
                    endpoint=_build_signal_endpoint(
                        self._otlp_endpoint,
                        "metrics",
                    )
                )

                tracer_provider = TracerProvider(resource=resource)
                span_processor = BatchSpanProcessor(span_exporter)

                tracer_provider.add_span_processor(span_processor)
                span_processor_registered = True

                metric_reader = PeriodicExportingMetricReader(metric_exporter)
                meter_provider = MeterProvider(
                    metric_readers=[metric_reader],
                    resource=resource,
                )

                tracer = tracer_provider.get_tracer("plugrag")
                meter = meter_provider.get_meter("plugrag")

                rag_executions = meter.create_counter(
                    name="plugrag.rag.executions",
                    unit="{execution}",
                    description=(
                        "Number of completed RAG orchestration attempts."
                    ),
                )

                rag_duration = meter.create_histogram(
                    name="plugrag.rag.duration",
                    unit="ms",
                    description="End-to-end RAG orchestration duration.",
                )

                stage_executions = meter.create_counter(
                    name="plugrag.rag.stage.executions",
                    unit="{execution}",
                    description=(
                        "Number of RAG pipeline stage executions."
                    ),
                )

                stage_duration = meter.create_histogram(
                    name="plugrag.rag.stage.duration",
                    unit="ms",
                    description=(
                        "Duration of individual RAG pipeline stages."
                    ),
                )

                self._tracer_provider = tracer_provider
                self._meter_provider = meter_provider
                self._tracer = tracer

                self._rag_executions = rag_executions
                self._rag_duration = rag_duration
                self._stage_executions = stage_executions
                self._stage_duration = stage_duration

                self._initialized = True

            except BaseException:
                self._shutdown_partial_resources(
                    tracer_provider=tracer_provider,
                    meter_provider=meter_provider,
                    span_processor=span_processor,
                    span_processor_registered=span_processor_registered,
                    metric_reader=metric_reader,
                    span_exporter=span_exporter,
                    metric_exporter=metric_exporter,
                )
                raise

    @staticmethod
    def _shutdown_partial_resources(
        *,
        tracer_provider: Any | None,
        meter_provider: Any | None,
        span_processor: Any | None,
        span_processor_registered: bool,
        metric_reader: Any | None,
        span_exporter: Any | None,
        metric_exporter: Any | None,
    ) -> None:
        """
        Best-effort cleanup while preserving the initialization exception.

        Each independently owned resource receives a cleanup attempt.
        BaseException is caught deliberately because this method executes
        during an already-failing initialization transaction.

        Provider ownership is respected:
            - MeterProvider owns its successfully attached reader/exporter.
            - TracerProvider owns its successfully registered processor.
            - Unregistered processors and unattached exporters remain
              directly owned by the initialization transaction.
        """

        if meter_provider is not None:
            try:
                meter_provider.shutdown()
            except BaseException:  # noqa: BLE001 - preserve startup exception
                _log_partial_cleanup_failure(
                    "partial_meter_provider_shutdown"
                )

        elif metric_reader is not None:
            try:
                metric_reader.shutdown()
            except BaseException:  # noqa: BLE001 - preserve startup exception
                _log_partial_cleanup_failure(
                    "partial_metric_reader_shutdown"
                )

        elif metric_exporter is not None:
            try:
                metric_exporter.shutdown()
            except BaseException:  # noqa: BLE001 - preserve startup exception
                _log_partial_cleanup_failure(
                    "partial_metric_exporter_shutdown"
                )

        if tracer_provider is not None:
            try:
                tracer_provider.shutdown()
            except BaseException:  # noqa: BLE001 - preserve startup exception
                _log_partial_cleanup_failure(
                    "partial_tracer_provider_shutdown"
                )

        if span_processor is not None and not span_processor_registered:
            try:
                span_processor.shutdown()
            except BaseException:  # noqa: BLE001 - preserve startup exception
                _log_partial_cleanup_failure(
                    "partial_span_processor_shutdown"
                )

        elif span_processor is None and span_exporter is not None:
            try:
                span_exporter.shutdown()
            except BaseException:  # noqa: BLE001 - preserve startup exception
                _log_partial_cleanup_failure(
                    "partial_span_exporter_shutdown"
                )

    def start_rag_operation(self) -> _OpenTelemetrySpan:
        """Create a span for one complete RAG orchestration attempt."""

        with self._lock:
            tracer = self._tracer if self.initialized else None

        if tracer is None:
            return _OpenTelemetrySpan(None)

        try:
            context_manager = tracer.start_as_current_span(
                "plugrag.rag.execute",
                record_exception=False,
                set_status_on_exception=False,
            )
            return _OpenTelemetrySpan(context_manager)
        except Exception:  # noqa: BLE001 - telemetry must be non-fatal
            _log_telemetry_failure("rag_operation_span_creation")
            return _OpenTelemetrySpan(None)

    def start_rag_stage(
        self,
        stage: RAGFailureStage,
    ) -> _OpenTelemetrySpan:
        """Create a span for one predefined RAG pipeline stage."""

        if not isinstance(stage, RAGFailureStage):
            return _OpenTelemetrySpan(None)

        with self._lock:
            tracer = self._tracer if self.initialized else None

        if tracer is None:
            return _OpenTelemetrySpan(None)

        try:
            context_manager = tracer.start_as_current_span(
                "plugrag.rag.stage",
                attributes={"plugrag.stage": stage.value},
                record_exception=False,
                set_status_on_exception=False,
            )
            return _OpenTelemetrySpan(context_manager)
        except Exception:  # noqa: BLE001 - telemetry must be non-fatal
            _log_telemetry_failure("rag_stage_span_creation")
            return _OpenTelemetrySpan(None)

    def record_rag_result(
        self,
        *,
        status: RAGExecutionStatus,
        duration_ms: float,
        failure_stage: RAGFailureStage | None,
    ) -> None:
        """Record a final RAG result using bounded metric attributes."""

        if not isinstance(status, RAGExecutionStatus):
            return

        if failure_stage is not None and not isinstance(
            failure_stage,
            RAGFailureStage,
        ):
            return

        if not _valid_duration(duration_ms):
            return

        with self._lock:
            if not self.initialized:
                return

            executions = self._rag_executions
            duration = self._rag_duration

        if executions is None or duration is None:
            return

        attributes = {
            "plugrag.status": status.value,
            "plugrag.failure_stage": (
                failure_stage.value if failure_stage is not None else "none"
            ),
        }

        try:
            executions.add(1, attributes=attributes)
            duration.record(duration_ms, attributes=attributes)
        except Exception:  # noqa: BLE001 - telemetry must be non-fatal
            _log_telemetry_failure("rag_result_metric_recording")

    def record_rag_stage(
        self,
        *,
        stage: RAGFailureStage,
        outcome: TelemetryOutcome,
        duration_ms: float,
    ) -> None:
        """Record a pipeline-stage measurement with bounded attributes."""

        if not isinstance(stage, RAGFailureStage):
            return

        if not isinstance(outcome, TelemetryOutcome):
            return

        if not _valid_duration(duration_ms):
            return

        with self._lock:
            if not self.initialized:
                return

            executions = self._stage_executions
            duration = self._stage_duration

        if executions is None or duration is None:
            return

        attributes = {
            "plugrag.stage": stage.value,
            "plugrag.outcome": outcome.value,
        }

        try:
            executions.add(1, attributes=attributes)
            duration.record(duration_ms, attributes=attributes)
        except Exception:  # noqa: BLE001 - telemetry must be non-fatal
            _log_telemetry_failure("rag_stage_metric_recording")

    def shutdown(self) -> None:
        """
        Shut down both SDK providers, attempting both even after failure.

        Shutdown is idempotent. The first provider exception is re-raised
        after both providers have been given an opportunity to terminate.

        The manager is permanently closed after this call.
        """

        with self._lock:
            if self._shutdown:
                return

            self._shutdown = True
            self._initialized = False

            tracer_provider = self._tracer_provider
            meter_provider = self._meter_provider

            self._tracer_provider = None
            self._meter_provider = None
            self._tracer = None

            self._rag_executions = None
            self._rag_duration = None
            self._stage_executions = None
            self._stage_duration = None

        # Preserve the first failure, including process-control exceptions,
        # while still giving every owned provider a shutdown opportunity.
        first_error: BaseException | None = None

        for provider in (meter_provider, tracer_provider):
            if provider is None:
                continue

            try:
                provider.shutdown()
            except BaseException as exc:  # noqa: BLE001 - finish all cleanup
                _log_partial_cleanup_failure("provider_shutdown")

                if first_error is None:
                    first_error = exc

        if first_error is not None:
            raise first_error


__all__ = ["OpenTelemetryManager"]
