
"""
Result models for the ingestion-to-chunking application pipeline.

The pipeline result combines the outcomes of ingestion and chunking
without replacing or duplicating their stage-specific result models.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from plugrag.application.chunking import BatchChunkingResult
from plugrag.application.ingestion import BatchIngestionResult
from plugrag.domain.models import Chunk


class PipelineStatus(str, Enum):
    """Overall outcome of a document-processing pipeline execution."""

    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"


@dataclass(frozen=True)
class PipelineResult:
    """
    Complete outcome of one ingestion-to-chunking execution.

    Stage-specific reports are retained so callers can inspect
    individual file and document outcomes.
    """

    source: Path
    status: PipelineStatus
    ingestion_result: BatchIngestionResult | None
    chunking_result: BatchChunkingResult | None
    duration_seconds: float
    error_stage: str | None = None
    error_type: str | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        """Reject invalid execution durations."""
        if self.duration_seconds < 0:
            raise ValueError("Pipeline duration cannot be negative.")

    @property
    def documents_ingested(self) -> int:
        """Number of documents retained after ingestion."""
        if self.ingestion_result is None:
            return 0

        return self.ingestion_result.documents_ingested

    @property
    def chunks_created(self) -> int:
        """Number of chunks successfully created."""
        if self.chunking_result is None:
            return 0

        return self.chunking_result.chunks_created

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        """Return successfully created chunks, or an empty tuple."""
        if self.chunking_result is None:
            return ()

        return self.chunking_result.chunks

    @property
    def has_failures(self) -> bool:
        """Whether any pipeline-level or stage-level failure occurred."""
        if self.error_type is not None:
            return True

        ingestion_failed = (
            self.ingestion_result is not None
            and self.ingestion_result.has_failures
        )

        chunking_failed = (
            self.chunking_result is not None
            and self.chunking_result.has_failures
        )

        return ingestion_failed or chunking_failed

    @property
    def is_successful(self) -> bool:
        """Whether execution completed without processing failures."""
        return self.status is PipelineStatus.SUCCESS
