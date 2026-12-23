"""
Application-facing telemetry contracts for PlugRAG.

This module defines the framework-independent observability interface
consumed by application services.

Architectural boundaries:
    - Uses only Python standard-library facilities and PlugRAG domain
      types.
    - Does not import OpenTelemetry, FastAPI, exporters, or infrastructure
      adapters.
    - Does not expose prompts, documents, retrieved evidence, generated
      responses, credentials, or raw exception messages.
    - Uses predefined execution stages and outcomes to keep telemetry
      dimensions bounded.
    - Does not own telemetry initialization or shutdown.

Concrete implementations may use OpenTelemetry, a no-op implementation,
or another compatible telemetry provider.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from enum import Enum
from types import TracebackType
from typing import Protocol, Self, runtime_checkable

from plugrag.application.generation.rag_execution_status import (
    RAGExecutionStatus,
)
from plugrag.application.generation.rag_failure_stage import (
    RAGFailureStage,
)


class TelemetryOutcome(str, Enum):
    """
    Normalized outcomes for instrumented RAG operations and stages.

    SKIPPED means that a stage was deliberately not executed. It does
    not imply an infrastructure or application failure.
    """

    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@runtime_checkable
class TelemetrySpan(Protocol):
    """
    Application-facing interface for a tracing scope.

    The concrete implementation owns activation and termination of
    the underlying tracing span.

    Application services can record a bounded outcome without importing
    OpenTelemetry-specific span or status classes.

    Implementations must not automatically attach exception messages,
    request contents, prompts, documents, or generated responses.
    """

    def set_outcome(self, outcome: TelemetryOutcome) -> None:
        """
        Record the normalized outcome of this tracing scope.

        Args:
            outcome: A predefined telemetry outcome.
        """

    def __enter__(self) -> Self:
        """
        Activate the tracing scope.

        Returns:
            The application-facing span interface.
        """

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        """
        Terminate the tracing scope.

        Implementations must not suppress application exceptions.

        Exception details must not be copied into telemetry attributes.

        Returns:
            None or False so application exceptions propagate normally.
        """


@runtime_checkable
class Telemetry(Protocol):
    """
    Application-level telemetry contract.

    Implementations must be safe to reuse across concurrent operations.

    Telemetry recording and exporting failures must be isolated by the
    implementation or integration boundary. They must not change the
    outcome of an otherwise successful application operation.

    This interface deliberately accepts explicit measurements instead
    of complete RAGResult objects. That prevents telemetry implementations
    from accidentally exporting sensitive application artifacts.
    """

    def start_rag_operation(
        self,
    ) -> AbstractContextManager[TelemetrySpan]:
        """
        Create a tracing scope for one complete RAG execution.

        Returns:
            A context manager responsible for activating and terminating
            the operation span.
        """

    def start_rag_stage(
        self,
        stage: RAGFailureStage,
    ) -> AbstractContextManager[TelemetrySpan]:
        """
        Create a tracing scope for one predefined RAG pipeline stage.

        Args:
            stage: A predefined application pipeline stage.

        Returns:
            A context manager responsible for the stage span.
        """

    def record_rag_result(
        self,
        *,
        status: RAGExecutionStatus,
        duration_ms: float,
        failure_stage: RAGFailureStage | None,
    ) -> None:
        """
        Record the final outcome of a RAG execution.

        Only bounded status and failure-stage values and total execution
        duration may be recorded.

        Args:
            status: Final RAG execution status.
            duration_ms: Total execution duration in milliseconds.
            failure_stage: Failed pipeline stage, or None when there
                was no operational stage failure.
        """

    def record_rag_stage(
        self,
        *,
        stage: RAGFailureStage,
        outcome: TelemetryOutcome,
        duration_ms: float,
    ) -> None:
        """
        Record a bounded pipeline-stage measurement.

        Args:
            stage: A predefined RAG pipeline stage.
            outcome: Normalized stage execution outcome.
            duration_ms: Stage execution duration in milliseconds.

        Arbitrary stage names, user-provided values, document identifiers,
        and provider-generated text are intentionally not accepted.
        """


__all__ = [
    "Telemetry",
    "TelemetryOutcome",
    "TelemetrySpan",
]
