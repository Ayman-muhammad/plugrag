"""
No-op telemetry implementation for PlugRAG.

This module provides a dependency-free implementation of the application
telemetry contract.

It is used when observability is disabled or when an application needs
a telemetry-compatible object without exporting instrumentation data.

Design guarantees:
    - No OpenTelemetry dependency.
    - No process-global state.
    - No background threads, exporters, or network activity.
    - Safe reuse across concurrent application operations.
    - Context managers never suppress application exceptions.
    - Recording methods do not inspect or retain telemetry values.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from types import TracebackType
from typing import Self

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


class _NoOpTelemetrySpan(AbstractContextManager[TelemetrySpan]):
    """
    Inert tracing scope implementing the TelemetrySpan contract.

    This class intentionally maintains no state. Each operation receives
    an independent instance, avoiding shared mutable context between
    concurrent requests.
    """

    __slots__ = ()

    def set_outcome(self, outcome: TelemetryOutcome) -> None:
        """
        Accept an outcome without recording or retaining it.

        Args:
            outcome: Normalized operation outcome.

        The value is intentionally ignored because this implementation
        performs no telemetry recording.
        """

    def __enter__(self) -> Self:
        """
        Enter the no-op tracing scope.

        Returns:
            This context manager instance.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        """
        Exit the no-op tracing scope without suppressing exceptions.

        Returns:
            False, ensuring any application exception propagates.
        """
        return False


class NoOpTelemetry(Telemetry):
    """
    Dependency-free implementation of the PlugRAG Telemetry contract.

    All operations are intentionally inert. This allows application
    services to use the same instrumentation interface regardless of
    whether observability is enabled.

    The implementation is stateless and safe to share across concurrent
    operations.
    """

    __slots__ = ()

    def start_rag_operation(
        self,
    ) -> AbstractContextManager[TelemetrySpan]:
        """
        Return an inert context manager for a complete RAG operation.

        Returns:
            A no-op tracing scope.
        """
        return _NoOpTelemetrySpan()

    def start_rag_stage(
        self,
        stage: RAGFailureStage,
    ) -> AbstractContextManager[TelemetrySpan]:
        """
        Return an inert context manager for a RAG pipeline stage.

        Args:
            stage: Predefined pipeline stage.

        Returns:
            A no-op tracing scope.
        """
        return _NoOpTelemetrySpan()

    def record_rag_result(
        self,
        *,
        status: RAGExecutionStatus,
        duration_ms: float,
        failure_stage: RAGFailureStage | None,
    ) -> None:
        """
        Ignore a final RAG execution measurement.

        Args:
            status: Final execution status.
            duration_ms: Total execution duration in milliseconds.
            failure_stage: Failed pipeline stage, if any.
        """

    def record_rag_stage(
        self,
        *,
        stage: RAGFailureStage,
        outcome: TelemetryOutcome,
        duration_ms: float,
    ) -> None:
        """
        Ignore a RAG pipeline-stage measurement.

        Args:
            stage: Predefined pipeline stage.
            outcome: Normalized stage outcome.
            duration_ms: Stage duration in milliseconds.
        """


__all__ = [
    "NoOpTelemetry",
]
