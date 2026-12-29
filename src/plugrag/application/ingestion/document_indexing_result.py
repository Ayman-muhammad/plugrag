"""Result models for indexing an uploaded document."""

from dataclasses import dataclass
from enum import Enum


class DocumentIndexingStatus(str, Enum):
    """Overall outcome of indexing one stored document."""

    INDEXED = "indexed"
    PARTIAL_SUCCESS = "partial_success"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class DocumentIndexingResult:
    """Safe, path-independent outcome of one document indexing operation."""

    status: DocumentIndexingStatus
    chunks_created: int
    chunks_embedded: int
    chunks_indexed: int
    duration_seconds: float
    error_stage: str | None = None
    error_type: str | None = None
    vector_cleanup_error_type: str | None = None
    file_cleanup_error_type: str | None = None

    def __post_init__(self) -> None:
        """Validate result counts and execution duration."""

        if self.chunks_created < 0:
            raise ValueError("Created chunk count cannot be negative.")

        if self.chunks_embedded < 0:
            raise ValueError("Embedded chunk count cannot be negative.")

        if self.chunks_indexed < 0:
            raise ValueError("Indexed chunk count cannot be negative.")

        if self.chunks_embedded > self.chunks_created:
            raise ValueError("Embedded chunks cannot exceed created chunks.")

        if self.chunks_indexed > self.chunks_embedded:
            raise ValueError("Indexed chunks cannot exceed embedded chunks.")

        if self.duration_seconds < 0:
            raise ValueError("Duration cannot be negative.")

        if self.error_type is not None and self.error_stage is None:
            raise ValueError("An error stage is required when an error exists.")

    @property
    def has_failures(self) -> bool:
        """Whether indexing or cleanup encountered a failure."""

        return any(
            error is not None
            for error in (
                self.error_type,
                self.vector_cleanup_error_type,
                self.file_cleanup_error_type,
            )
        ) or self.status is DocumentIndexingStatus.FAILED

    @property
    def is_successful(self) -> bool:
        """Whether all document indexing work completed successfully."""

        return self.status is DocumentIndexingStatus.INDEXED
