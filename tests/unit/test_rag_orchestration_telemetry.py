"""Unit tests for RAG orchestration telemetry integration.

These tests reuse the deterministic application-pipeline fixtures from
test_rag_orchestration_service.py. Infrastructure remains fake, while
the actual orchestration service and application services are exercised.

Coverage:
    - Operation and stage instrumentation on successful execution.
    - Structured operational failures.
    - Unexpected exception propagation and precise stage attribution.
    - Exceptions outside instrumented stages remaining unattributed.
    - Explicit generation-stage skipping when no evidence is available.
    - Best-effort telemetry failure isolation.
    - Logging failure isolation when telemetry recording also fails.
    - Span outcome and finalization failure isolation.
    - Concurrent execution isolation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock
from types import TracebackType
from typing import Self

import pytest
from test_rag_orchestration_service import make_request, make_service

import plugrag.application.generation.rag_orchestration_service as orchestration_module
from plugrag.application.generation.rag_execution_status import (
    RAGExecutionStatus,
)
from plugrag.application.generation.rag_failure_stage import (
    RAGFailureStage,
)
from plugrag.domain.exceptions.operational import (
    PlugRAGOperationalError,
)
from plugrag.observability.telemetry import TelemetryOutcome


@dataclass
class RecordingSpan:
    """In-memory telemetry span used by orchestration tests."""

    outcome: TelemetryOutcome | None = None
    entered: bool = False
    exited: bool = False

    def __enter__(self) -> Self:
        """Mark the span as entered and return this span."""

        self.entered = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        """Mark the span as exited without suppressing exceptions."""

        self.exited = True
        return False

    def set_outcome(self, outcome: TelemetryOutcome) -> None:
        """Record the final bounded span outcome."""

        self.outcome = outcome


@dataclass
class RecordingTelemetry:
    """Thread-safe recording implementation of the Telemetry protocol."""

    operation_spans: list[RecordingSpan] = field(default_factory=list)
    stage_spans: list[tuple[RAGFailureStage, RecordingSpan]] = field(
        default_factory=list
    )
    operation_records: list[dict[str, object]] = field(default_factory=list)
    stage_records: list[dict[str, object]] = field(default_factory=list)
    lock: Lock = field(default_factory=Lock)

    def start_rag_operation(self) -> RecordingSpan:
        """Create and register an operation span."""

        span = RecordingSpan()

        with self.lock:
            self.operation_spans.append(span)

        return span

    def start_rag_stage(
        self,
        stage: RAGFailureStage,
    ) -> RecordingSpan:
        """Create and register a stage span."""

        span = RecordingSpan()

        with self.lock:
            self.stage_spans.append((stage, span))

        return span

    def record_rag_result(
        self,
        status: RAGExecutionStatus,
        duration_ms: float,
        failure_stage: RAGFailureStage | None,
    ) -> None:
        """Record bounded operation-level result metadata."""

        with self.lock:
            self.operation_records.append(
                {
                    "status": status,
                    "duration_ms": duration_ms,
                    "failure_stage": failure_stage,
                }
            )

    def record_rag_stage(
        self,
        stage: RAGFailureStage,
        outcome: TelemetryOutcome,
        duration_ms: float,
    ) -> None:
        """Record bounded stage-level execution metadata."""

        with self.lock:
            self.stage_records.append(
                {
                    "stage": stage,
                    "outcome": outcome,
                    "duration_ms": duration_ms,
                }
            )


def build_instrumented_service(
    monkeypatch: pytest.MonkeyPatch,
    telemetry: RecordingTelemetry,
    **service_options,
):
    """Build the existing pipeline with an observable telemetry provider.

    The existing make_service() helper does not expose a telemetry
    argument. Replacing the module's NoOpTelemetry factory allows this
    test module to observe the injected provider without modifying the
    existing orchestration tests or production implementation.
    """

    monkeypatch.setattr(
        orchestration_module,
        "NoOpTelemetry",
        lambda: telemetry,
    )

    return make_service(**service_options)


def test_completed_execution_records_operation_and_all_executed_stages(
    monkeypatch: pytest.MonkeyPatch,
):
    """A successful pipeline records completed operation and stage outcomes."""

    telemetry = RecordingTelemetry()
    service, _ = build_instrumented_service(monkeypatch, telemetry)

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.COMPLETED

    assert len(telemetry.operation_spans) == 1

    operation_span = telemetry.operation_spans[0]
    assert operation_span.entered
    assert operation_span.exited
    assert operation_span.outcome is TelemetryOutcome.COMPLETED

    expected_stages = {
        RAGFailureStage.RETRIEVAL,
        RAGFailureStage.CONTEXT_ASSEMBLY,
        RAGFailureStage.PROMPT_CONSTRUCTION,
        RAGFailureStage.GENERATION,
    }

    recorded_stages = {
        stage for stage, _ in telemetry.stage_spans
    }

    assert recorded_stages == expected_stages

    for _, span in telemetry.stage_spans:
        assert span.entered
        assert span.exited
        assert span.outcome is TelemetryOutcome.COMPLETED

    assert len(telemetry.operation_records) == 1

    operation_record = telemetry.operation_records[0]
    assert operation_record["status"] is RAGExecutionStatus.COMPLETED
    assert operation_record["failure_stage"] is None
    assert operation_record["duration_ms"] >= 0.0

    assert len(telemetry.stage_records) == 4

    for record in telemetry.stage_records:
        assert record["outcome"] is TelemetryOutcome.COMPLETED
        assert record["duration_ms"] >= 0.0


@pytest.mark.parametrize(
    ("failure_option", "expected_stage", "error_message"),
    [
        (
            "vector_store_failure",
            RAGFailureStage.RETRIEVAL,
            "Retrieval unavailable.",
        ),
        (
            "token_counter_failure",
            RAGFailureStage.CONTEXT_ASSEMBLY,
            "Context assembly unavailable.",
        ),
        (
            "generation_failure",
            RAGFailureStage.GENERATION,
            "Generation unavailable.",
        ),
    ],
)
def test_operational_failures_record_failed_operation_and_stage(
    monkeypatch: pytest.MonkeyPatch,
    failure_option: str,
    expected_stage: RAGFailureStage,
    error_message: str,
):
    """Structured operational failures must be visible in telemetry."""

    telemetry = RecordingTelemetry()

    service_options = {
        failure_option: PlugRAGOperationalError(error_message),
    }

    service, _ = build_instrumented_service(
        monkeypatch,
        telemetry,
        **service_options,
    )

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.FAILED
    assert result.failure_stage is expected_stage

    assert telemetry.operation_spans[0].outcome is TelemetryOutcome.FAILED

    operation_record = telemetry.operation_records[0]
    assert operation_record["status"] is RAGExecutionStatus.FAILED
    assert operation_record["failure_stage"] is expected_stage

    failed_stage_records = [
        record
        for record in telemetry.stage_records
        if record["outcome"] is TelemetryOutcome.FAILED
    ]

    assert len(failed_stage_records) == 1
    assert failed_stage_records[0]["stage"] is expected_stage


@pytest.mark.parametrize(
    ("method_name", "expected_stage"),
    [
        (
            "_retrieve",
            RAGFailureStage.RETRIEVAL,
        ),
        (
            "_assemble_context",
            RAGFailureStage.CONTEXT_ASSEMBLY,
        ),
        (
            "_render_prompt",
            RAGFailureStage.PROMPT_CONSTRUCTION,
        ),
        (
            "_generate",
            RAGFailureStage.GENERATION,
        ),
    ],
)
def test_unexpected_stage_exceptions_are_attributed_to_operation(
    monkeypatch: pytest.MonkeyPatch,
    method_name: str,
    expected_stage: RAGFailureStage,
):
    """Unexpected exceptions must propagate and retain precise stage attribution."""

    telemetry = RecordingTelemetry()
    service, _ = build_instrumented_service(monkeypatch, telemetry)

    def raise_unexpected_exception(**kwargs):
        """Simulate an unexpected collaborator or application defect."""

        raise ValueError("Unexpected stage defect.")

    monkeypatch.setattr(
        service,
        method_name,
        raise_unexpected_exception,
    )

    with pytest.raises(ValueError, match="Unexpected stage defect"):
        service.execute(make_request())

    assert len(telemetry.operation_records) == 1

    operation_record = telemetry.operation_records[0]
    assert operation_record["status"] is RAGExecutionStatus.FAILED
    assert operation_record["failure_stage"] is expected_stage

    assert telemetry.operation_spans[0].outcome is TelemetryOutcome.FAILED

    failed_stage_spans = [
        (stage, span)
        for stage, span in telemetry.stage_spans
        if span.outcome is TelemetryOutcome.FAILED
    ]

    assert len(failed_stage_spans) == 1
    assert failed_stage_spans[0][0] is expected_stage

    failed_stage_records = [
        record
        for record in telemetry.stage_records
        if record["outcome"] is TelemetryOutcome.FAILED
    ]

    assert len(failed_stage_records) == 1
    assert failed_stage_records[0]["stage"] is expected_stage


def test_exception_outside_instrumented_stage_has_no_failure_stage(
    monkeypatch: pytest.MonkeyPatch,
):
    """Evidence snapshot contract failures must not be misattributed to retrieval."""

    telemetry = RecordingTelemetry()
    service, _ = build_instrumented_service(monkeypatch, telemetry)

    def fail_snapshot(result):
        """Simulate invalid evidence conversion after retrieval completes."""

        raise TypeError("Invalid retrieval result contract.")

    monkeypatch.setattr(
        orchestration_module.RetrievedEvidence,
        "from_search_result",
        staticmethod(fail_snapshot),
    )

    with pytest.raises(
        TypeError,
        match="Invalid retrieval result contract",
    ):
        service.execute(make_request())

    operation_record = telemetry.operation_records[0]

    assert operation_record["status"] is RAGExecutionStatus.FAILED
    assert operation_record["failure_stage"] is None

    retrieval_record = next(
        record
        for record in telemetry.stage_records
        if record["stage"] is RAGFailureStage.RETRIEVAL
    )

    assert retrieval_record["outcome"] is TelemetryOutcome.COMPLETED


def test_no_evidence_records_generation_as_skipped(
    monkeypatch: pytest.MonkeyPatch,
):
    """Generation is explicitly skipped when no evidence is selected."""

    telemetry = RecordingTelemetry()
    service, _ = build_instrumented_service(
        monkeypatch,
        telemetry,
        results=(),
    )

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.NO_EVIDENCE

    assert telemetry.operation_spans[0].outcome is TelemetryOutcome.SKIPPED

    generation_span_stages = [
        stage for stage, _ in telemetry.stage_spans
    ]

    assert RAGFailureStage.GENERATION not in generation_span_stages

    generation_record = next(
        record
        for record in telemetry.stage_records
        if record["stage"] is RAGFailureStage.GENERATION
    )

    assert generation_record["outcome"] is TelemetryOutcome.SKIPPED
    assert generation_record["duration_ms"] == 0.0

    assert telemetry.operation_records[0]["status"] is (
        RAGExecutionStatus.NO_EVIDENCE
    )


def test_telemetry_recording_failure_does_not_change_application_result(
    monkeypatch: pytest.MonkeyPatch,
):
    """A telemetry metric failure must not break successful generation."""

    telemetry = RecordingTelemetry()

    def fail_operation_recording(**kwargs) -> None:
        raise RuntimeError("Telemetry backend unavailable.")

    telemetry.record_rag_result = fail_operation_recording

    service, _ = build_instrumented_service(monkeypatch, telemetry)

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.COMPLETED
    assert result.has_generation_output


def test_telemetry_and_logging_failures_do_not_change_application_result(
    monkeypatch: pytest.MonkeyPatch,
):
    """A logging handler failure must not escape a telemetry failure boundary."""

    telemetry = RecordingTelemetry()
    telemetry_failure_calls = 0
    logging_failure_calls = 0

    def fail_operation_recording(**kwargs) -> None:
        """Simulate an unavailable telemetry metrics backend."""

        nonlocal telemetry_failure_calls
        telemetry_failure_calls += 1
        raise RuntimeError("Telemetry backend unavailable.")

    def fail_warning_logging(*args, **kwargs) -> None:
        """Simulate a broken logging handler."""

        nonlocal logging_failure_calls
        logging_failure_calls += 1
        raise RuntimeError("Logging handler unavailable.")

    telemetry.record_rag_result = fail_operation_recording

    monkeypatch.setattr(
        orchestration_module.logger,
        "warning",
        fail_warning_logging,
    )

    service, _ = build_instrumented_service(monkeypatch, telemetry)

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.COMPLETED
    assert result.has_generation_output

    # Both failure points must actually have been exercised.
    assert telemetry_failure_calls == 1
    assert logging_failure_calls == 1


def test_telemetry_span_activation_failure_does_not_break_execution(
    monkeypatch: pytest.MonkeyPatch,
):
    """A telemetry span activation failure must remain non-fatal."""

    telemetry = RecordingTelemetry()

    def fail_operation_span():
        raise RuntimeError("Tracing backend unavailable.")

    telemetry.start_rag_operation = fail_operation_span

    service, _ = build_instrumented_service(monkeypatch, telemetry)

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.COMPLETED
    assert result.has_generation_output


def test_stage_metric_recording_failure_does_not_break_execution(
    monkeypatch: pytest.MonkeyPatch,
):
    """A stage metric backend failure must not change the RAG result."""

    telemetry = RecordingTelemetry()

    def fail_stage_recording(**kwargs) -> None:
        raise RuntimeError("Stage metric backend unavailable.")

    telemetry.record_rag_stage = fail_stage_recording

    service, _ = build_instrumented_service(monkeypatch, telemetry)

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.COMPLETED
    assert result.has_generation_output


def test_span_outcome_recording_failure_does_not_break_execution(
    monkeypatch: pytest.MonkeyPatch,
):
    """A span outcome update failure must not change successful generation."""

    telemetry = RecordingTelemetry()

    def fail_outcome_recording(
        self,
        outcome: TelemetryOutcome,
    ) -> None:
        raise RuntimeError("Span outcome backend unavailable.")

    monkeypatch.setattr(
        RecordingSpan,
        "set_outcome",
        fail_outcome_recording,
    )

    service, _ = build_instrumented_service(monkeypatch, telemetry)

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.COMPLETED
    assert result.has_generation_output

    # Spans are still entered and exited even though outcome updates fail.
    assert telemetry.operation_spans
    assert telemetry.operation_spans[0].entered
    assert telemetry.operation_spans[0].exited


def test_span_finalization_failure_does_not_break_successful_execution(
    monkeypatch: pytest.MonkeyPatch,
):
    """A span exit failure must not replace a successful RAG result."""

    telemetry = RecordingTelemetry()

    def fail_span_exit(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        self.exited = True
        raise RuntimeError("Span finalization backend unavailable.")

    monkeypatch.setattr(
        RecordingSpan,
        "__exit__",
        fail_span_exit,
    )

    service, _ = build_instrumented_service(monkeypatch, telemetry)

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.COMPLETED
    assert result.has_generation_output

    assert telemetry.operation_spans
    assert telemetry.operation_spans[0].entered
    assert telemetry.operation_spans[0].exited


def test_span_finalization_failure_does_not_mask_application_exception(
    monkeypatch: pytest.MonkeyPatch,
):
    """A span exit failure must not mask the original application exception."""

    telemetry = RecordingTelemetry()

    def fail_span_exit(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        self.exited = True
        raise RuntimeError("Span finalization backend unavailable.")

    monkeypatch.setattr(
        RecordingSpan,
        "__exit__",
        fail_span_exit,
    )

    service, _ = build_instrumented_service(monkeypatch, telemetry)

    def raise_application_exception(**kwargs):
        """Simulate an unexpected application-layer failure."""

        raise ValueError("Original application failure.")

    monkeypatch.setattr(
        service,
        "_retrieve",
        raise_application_exception,
    )

    with pytest.raises(
        ValueError,
        match="Original application failure",
    ):
        service.execute(make_request())

    assert telemetry.operation_spans
    assert telemetry.operation_spans[0].entered
    assert telemetry.operation_spans[0].exited


def test_concurrent_executions_record_independent_telemetry(
    monkeypatch: pytest.MonkeyPatch,
):
    """Concurrent requests must each produce an independent operation record."""

    telemetry = RecordingTelemetry()
    service, _ = build_instrumented_service(monkeypatch, telemetry)

    queries = [
        "Explain retrieval architecture.",
        "Explain context assembly.",
        "Explain prompt construction.",
        "Explain generation handling.",
    ]

    def execute_query(query: str):
        return service.execute(make_request(query=query))

    with ThreadPoolExecutor(max_workers=len(queries)) as executor:
        results = list(executor.map(execute_query, queries))

    assert all(
        result.status is RAGExecutionStatus.COMPLETED
        for result in results
    )

    assert len(telemetry.operation_spans) == len(queries)
    assert len(telemetry.operation_records) == len(queries)
    assert len(telemetry.stage_spans) == len(queries) * 4
    assert len(telemetry.stage_records) == len(queries) * 4

    assert all(
        span.outcome is TelemetryOutcome.COMPLETED
        for span in telemetry.operation_spans
    )

    assert all(
        record["status"] is RAGExecutionStatus.COMPLETED
        for record in telemetry.operation_records
    )

    assert all(
        record["failure_stage"] is None
        for record in telemetry.operation_records
    )
