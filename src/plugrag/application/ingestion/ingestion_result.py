
"""
Result models for document ingestion.

These models represent both individual file outcomes and the
aggregate outcome of a batch ingestion operation.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from plugrag.domain.models import Document


class IngestionStatus(str, Enum):
    """Possible outcomes for an individual file."""

    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class FileIngestionResult:
    """
    Result of processing one source file.

    Attributes:
        source_path: Original file path.
        status: Processing outcome.
        documents: Documents retained for downstream processing.
        documents_extracted: Number of documents returned by the loader.
        duplicates_skipped: Number removed by duplicate filtering.
        reason: Explanation for a skipped file.
        error_type: Exception class name for failed files.
        error_message: Exception message for failed files.
    """

    source_path: Path
    status: IngestionStatus
    documents: tuple[Document, ...] = ()
    documents_extracted: int = 0
    duplicates_skipped: int = 0
    reason: str | None = None
    error_type: str | None = None
    error_message: str | None = None

    @property
    def documents_ingested(self) -> int:
        """Number of documents retained from this file."""
        return len(self.documents)


@dataclass(frozen=True)
class BatchIngestionResult:
    """
    Aggregate result of processing a file or directory.

    The result retains individual file outcomes so callers can
    inspect failures without losing successful documents.
    """

    source: Path
    files: tuple[FileIngestionResult, ...]

    @property
    def files_discovered(self) -> int:
        return len(self.files)

    @property
    def files_succeeded(self) -> int:
        return sum(
            result.status is IngestionStatus.SUCCESS
            for result in self.files
        )

    @property
    def files_failed(self) -> int:
        return sum(
            result.status is IngestionStatus.FAILED
            for result in self.files
        )

    @property
    def files_skipped(self) -> int:
        return sum(
            result.status is IngestionStatus.SKIPPED
            for result in self.files
        )

    @property
    def documents_extracted(self) -> int:
        return sum(result.documents_extracted for result in self.files)

    @property
    def documents_ingested(self) -> int:
        return sum(result.documents_ingested for result in self.files)

    @property
    def duplicates_skipped(self) -> int:
        return sum(result.duplicates_skipped for result in self.files)

    @property
    def documents(self) -> tuple[Document, ...]:
        """Flatten all retained documents in processing order."""
        return tuple(
            document
            for result in self.files
            for document in result.documents
        )

    @property
    def has_failures(self) -> bool:
        return self.files_failed > 0

    @property
    def is_successful(self) -> bool:
        """True when no files failed; skipped files are not failures."""
        return not self.has_failures
