
"""
Result models for batch embedding operations.

These models describe the outcome of embedding individual chunks and
aggregating those outcomes into a batch-level report.

They contain no model-loading or inference logic.
"""

from dataclasses import dataclass
from enum import Enum

from plugrag.domain.models import EmbeddedChunk


class EmbeddingStatus(str, Enum):
    """Possible outcomes of an embedding operation."""

    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


class BatchEmbeddingStatus(str, Enum):
    """Possible aggregate outcomes of a batch embedding operation."""

    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class ChunkEmbeddingResult:
    """
    Outcome of embedding one source chunk.

    A failed result retains the original chunk and an explanatory error.
    A successful result contains the EmbeddedChunk.
    """

    chunk_id: str
    status: EmbeddingStatus
    embedded_chunk: EmbeddedChunk | None = None
    error_type: str | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        if not self.chunk_id.strip():
            raise ValueError("Chunk ID cannot be empty.")

        if self.status is EmbeddingStatus.SUCCESS:
            if self.embedded_chunk is None:
                raise ValueError("Successful embedding result requires an embedded chunk.")

            if self.embedded_chunk.chunk_id != self.chunk_id:
                raise ValueError("Embedded chunk ID does not match the result chunk ID.")

            if self.error_message is not None:
                raise ValueError("Successful result cannot contain an error.")

        elif self.status is EmbeddingStatus.FAILED:
            if self.embedded_chunk is not None:
                raise ValueError("Failed embedding result cannot contain an embedded chunk.")

            if not self.error_message:
                raise ValueError("Failed embedding result requires an error message.")

        elif (
            self.status is EmbeddingStatus.SKIPPED
            and self.embedded_chunk is not None
        ):
            raise ValueError("Skipped embedding result cannot contain an embedded chunk.")

    @property
    def is_successful(self) -> bool:
        """Whether this chunk was embedded successfully."""
        return self.status is EmbeddingStatus.SUCCESS


@dataclass(frozen=True, slots=True)
class BatchEmbeddingResult:
    """
    Aggregate result of embedding a collection of chunks.

    The original result order is preserved.
    """

    status: BatchEmbeddingStatus
    results: tuple[ChunkEmbeddingResult, ...]
    model_name: str
    dimensions: int | None
    duration_seconds: float

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("Embedding model name cannot be empty.")

        if self.duration_seconds < 0:
            raise ValueError("Duration cannot be negative.")

        if self.dimensions is not None and self.dimensions <= 0:
            raise ValueError("Embedding dimensions must be positive.")

        if self.status is BatchEmbeddingStatus.SKIPPED and self.results:
            raise ValueError("Skipped batch cannot contain chunk results.")

    @property
    def total_chunks(self) -> int:
        """Number of chunks included in this batch result."""
        return len(self.results)

    @property
    def chunks_embedded(self) -> int:
        """Number of chunks embedded successfully."""
        return sum(result.is_successful for result in self.results)

    @property
    def chunks_failed(self) -> int:
        """Number of chunks that failed embedding."""
        return sum(result.status is EmbeddingStatus.FAILED for result in self.results)

    @property
    def chunks_skipped(self) -> int:
        """Number of chunks skipped."""
        return sum(result.status is EmbeddingStatus.SKIPPED for result in self.results)

    @property
    def embedded_chunks(self) -> tuple[EmbeddedChunk, ...]:
        """Return successful embedded chunks in their original order."""
        return tuple(
            result.embedded_chunk
            for result in self.results
            if result.embedded_chunk is not None
        )

    @property
    def has_failures(self) -> bool:
        """Whether at least one chunk failed."""
        return self.chunks_failed > 0

    @property
    def is_successful(self) -> bool:
        """Whether the batch completed without failures."""
        return self.status in (
            BatchEmbeddingStatus.SUCCESS,
            BatchEmbeddingStatus.SKIPPED,
        )
