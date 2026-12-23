"""Unit tests for the application-scoped OpenTelemetry manager."""

from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from plugrag.application.generation.rag_execution_status import (
    RAGExecutionStatus,
)
from plugrag.application.generation.rag_failure_stage import (
    RAGFailureStage,
)
from plugrag.observability.opentelemetry.manager import (
    OpenTelemetryManager,
    _build_signal_endpoint,
    _valid_duration,
)
from plugrag.observability.telemetry import (
    Telemetry,
    TelemetryOutcome,
)


@pytest.fixture
def sdk_mocks(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Replace SDK constructors with controlled, network-free test doubles."""

    trace_exporter_module = import_module(
        "opentelemetry.exporter.otlp.proto.http.trace_exporter"
    )
    metric_exporter_module = import_module(
        "opentelemetry.exporter.otlp.proto.http.metric_exporter"
    )
    trace_module = import_module("opentelemetry.sdk.trace")
    trace_export_module = import_module(
        "opentelemetry.sdk.trace.export"
    )
    metrics_module = import_module("opentelemetry.sdk.metrics")
    metric_export_module = import_module(
        "opentelemetry.sdk.metrics.export"
    )

    span_exporter = MagicMock(name="span_exporter")
    metric_exporter = MagicMock(name="metric_exporter")
    span_processor = MagicMock(name="span_processor")
    metric_reader = MagicMock(name="metric_reader")

    tracer_provider = MagicMock(name="tracer_provider")
    meter_provider = MagicMock(name="meter_provider")

    tracer = MagicMock(name="tracer")
    meter = MagicMock(name="meter")

    rag_executions = MagicMock(name="rag_executions")
    rag_duration = MagicMock(name="rag_duration")
    stage_executions = MagicMock(name="stage_executions")
    stage_duration = MagicMock(name="stage_duration")

    tracer_provider.get_tracer.return_value = tracer
    meter_provider.get_meter.return_value = meter

    meter.create_counter.side_effect = [
        rag_executions,
        stage_executions,
    ]
    meter.create_histogram.side_effect = [
        rag_duration,
        stage_duration,
    ]

    constructors = {
        "span_exporter": MagicMock(return_value=span_exporter),
        "metric_exporter": MagicMock(return_value=metric_exporter),
        "span_processor": MagicMock(return_value=span_processor),
        "metric_reader": MagicMock(return_value=metric_reader),
        "tracer_provider": MagicMock(return_value=tracer_provider),
        "meter_provider": MagicMock(return_value=meter_provider),
    }

    monkeypatch.setattr(
        trace_exporter_module,
        "OTLPSpanExporter",
        constructors["span_exporter"],
    )
    monkeypatch.setattr(
        metric_exporter_module,
        "OTLPMetricExporter",
        constructors["metric_exporter"],
    )
    monkeypatch.setattr(
        trace_module,
        "TracerProvider",
        constructors["tracer_provider"],
    )
    monkeypatch.setattr(
        trace_export_module,
        "BatchSpanProcessor",
        constructors["span_processor"],
    )
    monkeypatch.setattr(
        metrics_module,
        "MeterProvider",
        constructors["meter_provider"],
    )
    monkeypatch.setattr(
        metric_export_module,
        "PeriodicExportingMetricReader",
        constructors["metric_reader"],
    )

    return SimpleNamespace(
        constructors=constructors,
        span_exporter=span_exporter,
        metric_exporter=metric_exporter,
        span_processor=span_processor,
        metric_reader=metric_reader,
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        tracer=tracer,
        meter=meter,
        rag_executions=rag_executions,
        rag_duration=rag_duration,
        stage_executions=stage_executions,
        stage_duration=stage_duration,
    )


@pytest.fixture
def manager() -> OpenTelemetryManager:
    """Provide an uninitialized manager with valid configuration."""

    return OpenTelemetryManager(
        service_name="PlugRAG-Test",
        otlp_endpoint="http://localhost:4318",
    )


class TestSignalEndpoint:
    """Validate construction of signal-specific OTLP endpoints."""

    @pytest.mark.parametrize(
        ("base", "signal", "expected"),
        [
            (
                "http://localhost:4318",
                "traces",
                "http://localhost:4318/v1/traces",
            ),
            (
                "http://localhost:4318",
                "metrics",
                "http://localhost:4318/v1/metrics",
            ),
            (
                "https://collector.example.com",
                "traces",
                "https://collector.example.com/v1/traces",
            ),
            (
                "http://localhost:4318/otel",
                "traces",
                "http://localhost:4318/otel/v1/traces",
            ),
            (
                "http://localhost:4318/otel/",
                "metrics",
                "http://localhost:4318/otel/v1/metrics",
            ),
        ],
    )
    def test_builds_signal_endpoint(
        self,
        base: str,
        signal: str,
        expected: str,
    ) -> None:
        assert _build_signal_endpoint(base, signal) == expected

    def test_rejects_unsupported_signal(self) -> None:
        with pytest.raises(ValueError, match="Unsupported OTLP signal"):
            _build_signal_endpoint(
                "http://localhost:4318",
                "logs",
            )

    @pytest.mark.parametrize(
        "endpoint",
        [
            "",
            "localhost:4318",
            "ftp://localhost:4318",
            "file:///tmp/collector",
            "http:///missing-host",
            "http://user:password@localhost:4318",
            "http://localhost:4318?token=secret",
            "http://localhost:4318#fragment",
            "http://[invalid-ipv6",
        ],
    )
    def test_rejects_invalid_endpoint(self, endpoint: str) -> None:
        with pytest.raises(ValueError):
            _build_signal_endpoint(endpoint, "traces")


class TestDurationValidation:
    """Ensure telemetry measurements contain valid durations."""

    @pytest.mark.parametrize(
        "duration",
        [
            0,
            0.0,
            1,
            1.5,
            100.25,
        ],
    )
    def test_accepts_finite_non_negative_duration(
        self,
        duration: float,
    ) -> None:
        assert _valid_duration(duration) is True

    @pytest.mark.parametrize(
        "duration",
        [
            -1,
            -0.1,
            float("inf"),
            float("-inf"),
            float("nan"),
            True,
            False,
            None,
            "10",
            object(),
        ],
    )
    def test_rejects_invalid_duration(self, duration: object) -> None:
        assert _valid_duration(duration) is False


class TestManagerConstruction:
    """Verify construction does not initialize SDK resources."""

    def test_implements_telemetry_protocol(
        self,
        manager: OpenTelemetryManager,
    ) -> None:
        assert isinstance(manager, Telemetry)

    def test_does_not_initialize_during_construction(
        self,
        manager: OpenTelemetryManager,
    ) -> None:
        assert manager.initialized is False

    @pytest.mark.parametrize(
        ("service_name", "endpoint"),
        [
            ("", "http://localhost:4318"),
            ("   ", "http://localhost:4318"),
            (" PlugRAG", "http://localhost:4318"),
            ("PlugRAG ", "http://localhost:4318"),
            ("PlugRAG", ""),
            ("PlugRAG", "   "),
            ("PlugRAG", " http://localhost:4318"),
            ("PlugRAG", "http://localhost:4318 "),
            (123, "http://localhost:4318"),
            ("PlugRAG", None),
        ],
    )
    def test_rejects_invalid_configuration(
        self,
        service_name: object,
        endpoint: object,
    ) -> None:
        with pytest.raises(ValueError):
            OpenTelemetryManager(
                service_name=service_name,  # type: ignore[arg-type]
                otlp_endpoint=endpoint,  # type: ignore[arg-type]
            )

    def test_shutdown_before_initialization_is_safe(
        self,
        manager: OpenTelemetryManager,
    ) -> None:
        manager.shutdown()
        manager.shutdown()

        assert manager.initialized is False

    def test_shutdown_manager_cannot_be_reinitialized(
        self,
        manager: OpenTelemetryManager,
    ) -> None:
        manager.shutdown()

        with pytest.raises(RuntimeError, match="cannot be reinitialized"):
            manager.initialize()


class TestManagerInitialization:
    """Verify transactional, idempotent SDK initialization."""

    def test_initializes_all_resources(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        assert manager.initialized is True

        sdk_mocks.constructors["span_exporter"].assert_called_once_with(
            endpoint="http://localhost:4318/v1/traces"
        )
        sdk_mocks.constructors["metric_exporter"].assert_called_once_with(
            endpoint="http://localhost:4318/v1/metrics"
        )

        sdk_mocks.tracer_provider.add_span_processor.assert_called_once_with(
            sdk_mocks.span_processor
        )
        sdk_mocks.meter_provider.get_meter.assert_called_once_with("plugrag")

    def test_initialization_is_idempotent(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()
        manager.initialize()

        assert manager.initialized is True

        for constructor in sdk_mocks.constructors.values():
            constructor.assert_called_once()

    def test_preserves_service_name_in_resource(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        resources_module = import_module("opentelemetry.sdk.resources")
        resource_create = MagicMock(return_value=object())

        monkeypatch.setattr(
            resources_module.Resource,
            "create",
            resource_create,
        )

        manager.initialize()

        resource_create.assert_called_once_with(
            {"service.name": "PlugRAG-Test"}
        )

    def test_rolls_back_resources_when_meter_provider_creation_fails(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        sdk_mocks.constructors["meter_provider"].side_effect = RuntimeError(
            "simulated meter provider failure"
        )

        with pytest.raises(
            RuntimeError,
            match="simulated meter provider failure",
        ):
            manager.initialize()

        assert manager.initialized is False
        sdk_mocks.metric_reader.shutdown.assert_called_once()
        sdk_mocks.tracer_provider.shutdown.assert_called_once()

    def test_rolls_back_processor_when_registration_fails(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        sdk_mocks.tracer_provider.add_span_processor.side_effect = (
            RuntimeError("simulated processor registration failure")
        )

        with pytest.raises(
            RuntimeError,
            match="simulated processor registration failure",
        ):
            manager.initialize()

        assert manager.initialized is False
        sdk_mocks.tracer_provider.shutdown.assert_called_once()

        # The provider never completed ownership transfer of this processor.
        # Rollback must therefore explicitly attempt processor shutdown.
        sdk_mocks.span_processor.shutdown.assert_called_once()


class TestSpanRecording:
    """Verify safe span creation and outcome recording."""

    def test_creates_rag_operation_span(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        span = manager.start_rag_operation()

        assert span is not None
        sdk_mocks.tracer.start_as_current_span.assert_called_once_with(
            "plugrag.rag.execute",
            record_exception=False,
            set_status_on_exception=False,
        )

    def test_creates_stage_span_with_bounded_attribute(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        stage = next(iter(RAGFailureStage))
        manager.start_rag_stage(stage)

        sdk_mocks.tracer.start_as_current_span.assert_called_once_with(
            "plugrag.rag.stage",
            attributes={"plugrag.stage": stage.value},
            record_exception=False,
            set_status_on_exception=False,
        )

    def test_invalid_stage_does_not_create_span(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        manager.start_rag_stage("untrusted-stage")  # type: ignore[arg-type]

        sdk_mocks.tracer.start_as_current_span.assert_not_called()

    def test_uninitialized_manager_returns_inert_span(
        self,
        manager: OpenTelemetryManager,
    ) -> None:
        span = manager.start_rag_operation()

        with span:
            span.set_outcome(TelemetryOutcome.COMPLETED)

        assert manager.initialized is False

    def test_span_records_completed_outcome(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        context_manager = MagicMock()
        underlying_span = MagicMock()
        context_manager.__enter__.return_value = underlying_span
        context_manager.__exit__.return_value = False
        sdk_mocks.tracer.start_as_current_span.return_value = context_manager

        with manager.start_rag_operation() as span:
            span.set_outcome(TelemetryOutcome.COMPLETED)

        underlying_span.set_attribute.assert_called_once_with(
            "plugrag.outcome",
            TelemetryOutcome.COMPLETED.value,
        )
        underlying_span.set_status.assert_called_once()

    def test_span_records_failed_outcome(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        context_manager = MagicMock()
        underlying_span = MagicMock()
        context_manager.__enter__.return_value = underlying_span
        context_manager.__exit__.return_value = False
        sdk_mocks.tracer.start_as_current_span.return_value = context_manager

        with manager.start_rag_operation() as span:
            span.set_outcome(TelemetryOutcome.FAILED)

        underlying_span.set_attribute.assert_called_once_with(
            "plugrag.outcome",
            TelemetryOutcome.FAILED.value,
        )
        underlying_span.set_status.assert_called_once()

    def test_span_does_not_suppress_application_exception(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        context_manager = MagicMock()
        context_manager.__enter__.return_value = MagicMock()
        context_manager.__exit__.return_value = True
        sdk_mocks.tracer.start_as_current_span.return_value = context_manager

        with (
            pytest.raises(RuntimeError, match="application failure"),
            manager.start_rag_operation(),
        ):
            raise RuntimeError("application failure")

    def test_span_activation_failure_is_non_fatal(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        context_manager = MagicMock()
        context_manager.__enter__.side_effect = RuntimeError(
            "private exporter failure detail"
        )
        sdk_mocks.tracer.start_as_current_span.return_value = context_manager

        with manager.start_rag_operation() as span:
            span.set_outcome(TelemetryOutcome.COMPLETED)

    def test_span_finalization_failure_is_non_fatal(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        context_manager = MagicMock()
        context_manager.__enter__.return_value = MagicMock()
        context_manager.__exit__.side_effect = RuntimeError(
            "private exporter failure detail"
        )
        sdk_mocks.tracer.start_as_current_span.return_value = context_manager

        with manager.start_rag_operation():
            pass


class TestMetricRecording:
    """Verify metric values and attributes remain bounded."""

    def test_records_rag_result(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        status = next(iter(RAGExecutionStatus))
        failure_stage = next(iter(RAGFailureStage))

        manager.record_rag_result(
            status=status,
            duration_ms=125.5,
            failure_stage=failure_stage,
        )

        expected_attributes = {
            "plugrag.status": status.value,
            "plugrag.failure_stage": failure_stage.value,
        }

        sdk_mocks.rag_executions.add.assert_called_once_with(
            1,
            attributes=expected_attributes,
        )
        sdk_mocks.rag_duration.record.assert_called_once_with(
            125.5,
            attributes=expected_attributes,
        )

    def test_records_rag_result_without_failure_stage(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        status = next(iter(RAGExecutionStatus))

        manager.record_rag_result(
            status=status,
            duration_ms=50,
            failure_stage=None,
        )

        sdk_mocks.rag_executions.add.assert_called_once_with(
            1,
            attributes={
                "plugrag.status": status.value,
                "plugrag.failure_stage": "none",
            },
        )

    def test_records_stage_measurement(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        stage = next(iter(RAGFailureStage))
        outcome = TelemetryOutcome.COMPLETED

        manager.record_rag_stage(
            stage=stage,
            outcome=outcome,
            duration_ms=22.75,
        )

        expected_attributes = {
            "plugrag.stage": stage.value,
            "plugrag.outcome": outcome.value,
        }

        sdk_mocks.stage_executions.add.assert_called_once_with(
            1,
            attributes=expected_attributes,
        )
        sdk_mocks.stage_duration.record.assert_called_once_with(
            22.75,
            attributes=expected_attributes,
        )

    def test_ignores_invalid_rag_result_inputs(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        manager.record_rag_result(
            status="invalid",  # type: ignore[arg-type]
            duration_ms=10,
            failure_stage=None,
        )
        manager.record_rag_result(
            status=next(iter(RAGExecutionStatus)),
            duration_ms=-1,
            failure_stage=None,
        )
        manager.record_rag_result(
            status=next(iter(RAGExecutionStatus)),
            duration_ms=10,
            failure_stage="untrusted",  # type: ignore[arg-type]
        )

        sdk_mocks.rag_executions.add.assert_not_called()
        sdk_mocks.rag_duration.record.assert_not_called()

    def test_ignores_invalid_stage_measurement_inputs(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        manager.record_rag_stage(
            stage="untrusted",  # type: ignore[arg-type]
            outcome=TelemetryOutcome.COMPLETED,
            duration_ms=10,
        )
        manager.record_rag_stage(
            stage=next(iter(RAGFailureStage)),
            outcome="untrusted",  # type: ignore[arg-type]
            duration_ms=10,
        )
        manager.record_rag_stage(
            stage=next(iter(RAGFailureStage)),
            outcome=TelemetryOutcome.COMPLETED,
            duration_ms=float("nan"),
        )

        sdk_mocks.stage_executions.add.assert_not_called()
        sdk_mocks.stage_duration.record.assert_not_called()

    def test_metric_recording_failure_is_non_fatal(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()
        sdk_mocks.rag_executions.add.side_effect = RuntimeError(
            "private exporter failure detail"
        )

        manager.record_rag_result(
            status=next(iter(RAGExecutionStatus)),
            duration_ms=10,
            failure_stage=None,
        )


class TestManagerShutdown:
    """Verify provider cleanup and failure isolation."""

    def test_shuts_down_both_providers(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        manager.shutdown()

        sdk_mocks.meter_provider.shutdown.assert_called_once()
        sdk_mocks.tracer_provider.shutdown.assert_called_once()
        assert manager.initialized is False

    def test_shutdown_is_idempotent(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        manager.shutdown()
        manager.shutdown()

        sdk_mocks.meter_provider.shutdown.assert_called_once()
        sdk_mocks.tracer_provider.shutdown.assert_called_once()

    def test_attempts_both_providers_when_one_fails(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()

        sdk_mocks.meter_provider.shutdown.side_effect = RuntimeError(
            "meter shutdown failure"
        )

        with pytest.raises(RuntimeError, match="meter shutdown failure"):
            manager.shutdown()

        sdk_mocks.meter_provider.shutdown.assert_called_once()
        sdk_mocks.tracer_provider.shutdown.assert_called_once()
        assert manager.initialized is False

    def test_attempts_both_providers_when_process_control_signal_occurs(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        """Attempt both provider shutdowns without swallowing process signals."""

        manager.initialize()

        sdk_mocks.meter_provider.shutdown.side_effect = KeyboardInterrupt(
            "simulated shutdown interruption"
        )

        with pytest.raises(
            KeyboardInterrupt,
            match="simulated shutdown interruption",
        ):
            manager.shutdown()

        sdk_mocks.meter_provider.shutdown.assert_called_once()
        sdk_mocks.tracer_provider.shutdown.assert_called_once()
        assert manager.initialized is False

    def test_shutdown_clears_recording_resources(
        self,
        manager: OpenTelemetryManager,
        sdk_mocks: SimpleNamespace,
    ) -> None:
        manager.initialize()
        manager.shutdown()

        manager.record_rag_result(
            status=next(iter(RAGExecutionStatus)),
            duration_ms=10,
            failure_stage=None,
        )

        sdk_mocks.rag_executions.add.assert_not_called()
        sdk_mocks.rag_duration.record.assert_not_called()


class TestManagerIsolation:
    """Ensure separate managers do not share SDK resources."""

    def test_instances_own_independent_resources(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        first_sdk = _install_independent_sdk_mocks(monkeypatch)
        first_manager = OpenTelemetryManager(
            service_name="PlugRAG-First",
            otlp_endpoint="http://localhost:4318",
        )
        first_manager.initialize()

        second_sdk = _install_independent_sdk_mocks(monkeypatch)
        second_manager = OpenTelemetryManager(
            service_name="PlugRAG-Second",
            otlp_endpoint="http://localhost:5318",
        )
        second_manager.initialize()

        assert first_manager.initialized is True
        assert second_manager.initialized is True

        assert first_manager._tracer_provider is not (
            second_manager._tracer_provider
        )
        assert first_manager._meter_provider is not (
            second_manager._meter_provider
        )

        assert first_sdk.tracer_provider is not second_sdk.tracer_provider
        assert first_sdk.meter_provider is not second_sdk.meter_provider

        first_manager.shutdown()
        second_manager.shutdown()


def _install_independent_sdk_mocks(
    monkeypatch: pytest.MonkeyPatch,
) -> SimpleNamespace:
    """Install a fresh set of SDK test doubles for one manager instance."""

    modules = {
        "trace_exporter": import_module(
            "opentelemetry.exporter.otlp.proto.http.trace_exporter"
        ),
        "metric_exporter": import_module(
            "opentelemetry.exporter.otlp.proto.http.metric_exporter"
        ),
        "trace": import_module("opentelemetry.sdk.trace"),
        "trace_export": import_module(
            "opentelemetry.sdk.trace.export"
        ),
        "metrics": import_module("opentelemetry.sdk.metrics"),
        "metric_export": import_module(
            "opentelemetry.sdk.metrics.export"
        ),
    }

    objects = {
        name: MagicMock(name=name)
        for name in (
            "span_exporter",
            "metric_exporter",
            "span_processor",
            "metric_reader",
            "tracer_provider",
            "meter_provider",
            "tracer",
            "meter",
        )
    }

    objects["tracer_provider"].get_tracer.return_value = objects["tracer"]
    objects["meter_provider"].get_meter.return_value = objects["meter"]

    objects["meter"].create_counter.side_effect = [
        MagicMock(),
        MagicMock(),
    ]
    objects["meter"].create_histogram.side_effect = [
        MagicMock(),
        MagicMock(),
    ]

    monkeypatch.setattr(
        modules["trace_exporter"],
        "OTLPSpanExporter",
        MagicMock(return_value=objects["span_exporter"]),
    )
    monkeypatch.setattr(
        modules["metric_exporter"],
        "OTLPMetricExporter",
        MagicMock(return_value=objects["metric_exporter"]),
    )
    monkeypatch.setattr(
        modules["trace"],
        "TracerProvider",
        MagicMock(return_value=objects["tracer_provider"]),
    )
    monkeypatch.setattr(
        modules["trace_export"],
        "BatchSpanProcessor",
        MagicMock(return_value=objects["span_processor"]),
    )
    monkeypatch.setattr(
        modules["metrics"],
        "MeterProvider",
        MagicMock(return_value=objects["meter_provider"]),
    )
    monkeypatch.setattr(
        modules["metric_export"],
        "PeriodicExportingMetricReader",
        MagicMock(return_value=objects["metric_reader"]),
    )

    return SimpleNamespace(**objects)
