
"""
Result models for the ingestion-to-chunking-to-embedding pipeline.

The combined result preserves the reports produced by the existing
processing and embedding application services.

It provides an overall execution status without duplicating
file-level, document-level, or chunk-level result information.
"""

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from pathlib import Path

from plugrag.application.embeddings import BatchEmbeddingResult
from plugrag.application.pipeline.pipeline_result import (
    PipelineResult,
)
from plugrag.domain.models import EmbeddedChunk


class EmbeddingPipelineStatus(str, Enum):
    """Overall outcome of an ingestion-to-embedding execution."""

    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class EmbeddingPipelineResult:
    """
    Complete outcome of one ingestion-to-embedding execution.

    Attributes:
        source:
            Original file or directory supplied to the pipeline.
        status:
            Overall execution outcome.
        processing_result:
            Existing ingestion-to-chunking report.
        embedding_result:
            Existing batch embedding report.
        duration_seconds:
            Total elapsed execution time.
        error_stage:
            Stage where an unexpected orchestration error occurred.
        error_type:
            Exception class name, when an unexpected error occurred.
        error_message:
            Exception message, when an unexpected error occurred.

    Stage-specific results remain available for detailed diagnostics.
    """

    source: Path
    status: EmbeddingPipelineStatus
    processing_result: PipelineResult | None
    embedding_result: BatchEmbeddingResult | None
    duration_seconds: float
    error_stage: str | None = None
    error_type: str | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        """Validate execution metadata."""

        if not isinstance(self.source, Path):
            raise TypeError("Source must be a pathlib.Path instance.")

        if not isinstance(self.status, EmbeddingPipelineStatus):
            raise TypeError("Status must be an EmbeddingPipelineStatus.")

        if (
            isinstance(self.duration_seconds, bool)
            or not isinstance(self.duration_seconds, (int, float))
            or not isfinite(self.duration_seconds)
            or self.duration_seconds < 0
        ):
            raise ValueError("Pipeline duration must be a finite, non-negative number.")

        if self.error_type is not None and not self.error_type.strip():
            raise ValueError("Error type cannot be blank.")

        if self.error_stage is not None and not self.error_stage.strip():
            raise ValueError("Error stage cannot be blank.")

        if self.error_message is not None and not isinstance(self.error_message, str):
            raise TypeError("Error message must be a string or None.")

    @property
    def documents_ingested(self) -> int:
        """Number of documents retained after ingestion."""

        if self.processing_result is None:
            return 0

        return self.processing_result.documents_ingested

    @property
    def chunks_created(self) -> int:
        """Number of chunks successfully created."""

        if self.processing_result is None:
            return 0

        return self.processing_result.chunks_created

    @property
    def chunks_embedded(self) -> int:
        """Number of chunks successfully converted into embeddings."""

        if self.embedding_result is None:
            return 0

        return self.embedding_result.chunks_embedded

    @property
    def embedded_chunks(self) -> tuple[EmbeddedChunk, ...]:
        """Return successful embedded chunks in their original order."""

        if self.embedding_result is None:
            return ()

        return self.embedding_result.embedded_chunks

    @property
    def has_failures(self) -> bool:
        """Whether an orchestration or processing stage failed."""

        if self.error_type is not None:
            return True

        if (
            self.processing_result is not None
            and self.processing_result.has_failures
        ):
            return True

        return (
            self.embedding_result is not None
            and self.embedding_result.has_failures
        )

    @property
    def is_successful(self) -> bool:
        """Whether the complete pipeline embedded all available chunks."""

        return self.status is EmbeddingPipelineStatus.SUCCESS
