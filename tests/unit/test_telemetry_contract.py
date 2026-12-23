"""Tests for PlugRAG's application-facing telemetry contracts."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from threading import Barrier
from typing import cast

import pytest

from plugrag.application.generation.rag_execution_status import (
    RAGExecutionStatus,
)
from plugrag.application.generation.rag_failure_stage import (
    RAGFailureStage,
)
from plugrag.observability.noop_telemetry import NoOpTelemetry
from plugrag.observability.telemetry import (
    Telemetry,
    TelemetryOutcome,
    TelemetrySpan,
)


@pytest.fixture
def telemetry() -> NoOpTelemetry:
    """Provide a fresh no-op telemetry instance for each test."""
    return NoOpTelemetry()


class TestNoOpTelemetryContract:
    """Verify protocol compatibility and inert recording behavior."""

    def test_implementation_satisfies_telemetry_protocol(
        self,
        telemetry: NoOpTelemetry,
    ) -> None:
        assert isinstance(telemetry, Telemetry)

    @pytest.mark.parametrize(
        "stage",
        [
            RAGFailureStage.RETRIEVAL,
            RAGFailureStage.CONTEXT_ASSEMBLY,
            RAGFailureStage.PROMPT_CONSTRUCTION,
            RAGFailureStage.GENERATION,
        ],
    )
    def test_stage_scope_returns_telemetry_span(
        self,
        telemetry: NoOpTelemetry,
        stage: RAGFailureStage,
    ) -> None:
        span = telemetry.start_rag_stage(stage)

        assert isinstance(span, AbstractContextManager)
        assert isinstance(cast(object, span), TelemetrySpan)

    def test_operation_scope_returns_telemetry_span(
        self,
        telemetry: NoOpTelemetry,
    ) -> None:
        span = telemetry.start_rag_operation()

        assert isinstance(span, AbstractContextManager)
        assert isinstance(cast(object, span), TelemetrySpan)

    def test_operation_scope_returns_same_instance_on_entry(
        self,
        telemetry: NoOpTelemetry,
    ) -> None:
        span = telemetry.start_rag_operation()

        with span as active_span:
            assert active_span is span

    def test_stage_scope_returns_same_instance_on_entry(
        self,
        telemetry: NoOpTelemetry,
    ) -> None:
        span = telemetry.start_rag_stage(RAGFailureStage.RETRIEVAL)

        with span as active_span:
            assert active_span is span

    @pytest.mark.parametrize(
        "outcome",
        [
            TelemetryOutcome.COMPLETED,
            TelemetryOutcome.FAILED,
            TelemetryOutcome.SKIPPED,
        ],
    )
    def test_span_accepts_all_defined_outcomes(
        self,
        telemetry: NoOpTelemetry,
        outcome: TelemetryOutcome,
    ) -> None:
        with telemetry.start_rag_operation() as span:
            span.set_outcome(outcome)

    @pytest.mark.parametrize(
        "status",
        [
            RAGExecutionStatus.COMPLETED,
            RAGExecutionStatus.INCOMPLETE,
            RAGExecutionStatus.NO_EVIDENCE,
            RAGExecutionStatus.FAILED,
        ],
    )
    def test_result_recording_accepts_all_execution_statuses(
        self,
        telemetry: NoOpTelemetry,
        status: RAGExecutionStatus,
    ) -> None:
        telemetry.record_rag_result(
            status=status,
            duration_ms=12.5,
            failure_stage=None,
        )

    @pytest.mark.parametrize(
        "stage",
        [
            RAGFailureStage.RETRIEVAL,
            RAGFailureStage.CONTEXT_ASSEMBLY,
            RAGFailureStage.PROMPT_CONSTRUCTION,
            RAGFailureStage.GENERATION,
        ],
    )
    def test_stage_recording_accepts_all_defined_stages(
        self,
        telemetry: NoOpTelemetry,
        stage: RAGFailureStage,
    ) -> None:
        telemetry.record_rag_stage(
            stage=stage,
            outcome=TelemetryOutcome.COMPLETED,
            duration_ms=2.5,
        )

    def test_failed_result_can_record_failure_stage(
        self,
        telemetry: NoOpTelemetry,
    ) -> None:
        telemetry.record_rag_result(
            status=RAGExecutionStatus.FAILED,
            duration_ms=15.0,
            failure_stage=RAGFailureStage.GENERATION,
        )

    def test_recording_methods_return_none(
        self,
        telemetry: NoOpTelemetry,
    ) -> None:
        assert (
            telemetry.record_rag_result(
                status=RAGExecutionStatus.COMPLETED,
                duration_ms=10.0,
                failure_stage=None,
            )
            is None
        )

        assert (
            telemetry.record_rag_stage(
                stage=RAGFailureStage.RETRIEVAL,
                outcome=TelemetryOutcome.COMPLETED,
                duration_ms=3.0,
            )
            is None
        )


class TestNoOpTelemetryExceptionSafety:
    """Verify tracing scopes never interfere with application exceptions."""

    def test_operation_scope_does_not_suppress_exception(
        self,
        telemetry: NoOpTelemetry,
    ) -> None:
        marker = RuntimeError("expected application failure")

        with pytest.raises(RuntimeError) as captured, telemetry.start_rag_operation():
            raise marker

        assert captured.value is marker

    def test_stage_scope_does_not_suppress_exception(
        self,
        telemetry: NoOpTelemetry,
    ) -> None:
        marker = ValueError("expected stage failure")

        with pytest.raises(ValueError) as captured, telemetry.start_rag_stage(
            RAGFailureStage.RETRIEVAL
        ):
            raise marker

        assert captured.value is marker

    def test_operation_scope_handles_normal_exit(
        self,
        telemetry: NoOpTelemetry,
    ) -> None:
        with telemetry.start_rag_operation():
            pass

    def test_stage_scope_handles_normal_exit(
        self,
        telemetry: NoOpTelemetry,
    ) -> None:
        with telemetry.start_rag_stage(RAGFailureStage.GENERATION):
            pass


class TestNoOpTelemetryIsolation:
    """Verify independent scopes and concurrent reuse."""

    def test_each_operation_receives_a_distinct_span(
        self,
        telemetry: NoOpTelemetry,
    ) -> None:
        first = telemetry.start_rag_operation()
        second = telemetry.start_rag_operation()

        assert first is not second

    def test_each_stage_receives_a_distinct_span(
        self,
        telemetry: NoOpTelemetry,
    ) -> None:
        first = telemetry.start_rag_stage(RAGFailureStage.RETRIEVAL)
        second = telemetry.start_rag_stage(RAGFailureStage.GENERATION)

        assert first is not second

    def test_concurrent_operations_complete_independently(
        self,
        telemetry: NoOpTelemetry,
    ) -> None:
        worker_count = 8
        barrier = Barrier(worker_count)

        def execute_operation(index: int) -> int:
            with telemetry.start_rag_operation() as span:
                barrier.wait(timeout=5)
                span.set_outcome(TelemetryOutcome.COMPLETED)

                telemetry.record_rag_result(
                    status=RAGExecutionStatus.COMPLETED,
                    duration_ms=float(index + 1),
                    failure_stage=None,
                )

                return index

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            results = list(
                executor.map(execute_operation, range(worker_count))
            )

        assert results == list(range(worker_count))

    def test_concurrent_stage_scopes_complete_independently(
        self,
        telemetry: NoOpTelemetry,
    ) -> None:
        stages = list(RAGFailureStage)
        barrier = Barrier(len(stages))

        def execute_stage(stage: RAGFailureStage) -> RAGFailureStage:
            with telemetry.start_rag_stage(stage) as span:
                barrier.wait(timeout=5)
                span.set_outcome(TelemetryOutcome.COMPLETED)

                telemetry.record_rag_stage(
                    stage=stage,
                    outcome=TelemetryOutcome.COMPLETED,
                    duration_ms=1.0,
                )

            return stage

        with ThreadPoolExecutor(max_workers=len(stages)) as executor:
            results = list(executor.map(execute_stage, stages))

        assert results == stages
