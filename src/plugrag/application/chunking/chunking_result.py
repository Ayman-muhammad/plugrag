
"""
Result models for batch document chunking.

These models capture the outcome of chunking each document and
provide aggregate information about the complete operation.
"""

from dataclasses import dataclass
from enum import Enum

from plugrag.domain.models import Chunk


class ChunkingStatus(str, Enum):
    """Possible outcomes when chunking an individual document."""

    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class DocumentChunkingResult:
    """
    Result of chunking one document.

    Attributes:
        document_id: Identity of the original document.
        source: Original document source.
        status: Outcome of the chunking operation.
        chunks: Chunks successfully produced for the document.
        reason: Explanation when the document is skipped.
        error_type: Exception class name when chunking fails.
        error_message: Exception message when chunking fails.
    """

    document_id: str
    source: str
    status: ChunkingStatus
    chunks: tuple[Chunk, ...] = ()
    reason: str | None = None
    error_type: str | None = None
    error_message: str | None = None

    @property
    def chunks_created(self) -> int:
        """Number of chunks produced for this document."""
        return len(self.chunks)


@dataclass(frozen=True)
class BatchChunkingResult:
    """
    Aggregate result of chunking multiple documents.

    Individual document outcomes are retained so that callers can
    inspect failures without losing successful chunks.
    """

    documents: tuple[DocumentChunkingResult, ...]

    @property
    def documents_processed(self) -> int:
        """Number of documents presented to the chunking service."""
        return len(self.documents)

    @property
    def documents_succeeded(self) -> int:
        return sum(
            result.status is ChunkingStatus.SUCCESS
            for result in self.documents
        )

    @property
    def documents_failed(self) -> int:
        return sum(
            result.status is ChunkingStatus.FAILED
            for result in self.documents
        )

    @property
    def documents_skipped(self) -> int:
        return sum(
            result.status is ChunkingStatus.SKIPPED
            for result in self.documents
        )

    @property
    def chunks_created(self) -> int:
        return sum(result.chunks_created for result in self.documents)

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        """Flatten all successfully created chunks in processing order."""
        return tuple(
            chunk
            for result in self.documents
            for chunk in result.chunks
        )

    @property
    def has_failures(self) -> bool:
        return self.documents_failed > 0

    @property
    def is_successful(self) -> bool:
        """True when no documents failed; skipped documents are not failures."""
        return not self.has_failures
