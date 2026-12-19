
"""
Reusable ingestion-to-chunking application pipeline.

This service coordinates two independent application services:

    1. BatchIngestor: discovers files and extracts documents.
    2. BatchChunker: converts retained documents into chunks.

It handles orchestration, result preservation, error reporting,
and execution-duration measurement. It does not implement parsing,
duplicate detection, or chunk-splitting algorithms.
"""

from pathlib import Path
from time import perf_counter
from typing import Protocol

from plugrag.application.chunking import BatchChunkingResult
from plugrag.application.ingestion import BatchIngestionResult
from plugrag.application.pipeline.pipeline_result import (
    PipelineResult,
    PipelineStatus,
)
from plugrag.domain.models import Document


class _Ingestor(Protocol):
    """Structural contract required from an ingestion service."""

    def ingest(self, source: str | Path) -> BatchIngestionResult:
        """Ingest documents from a file or directory."""
        ...


class _Chunker(Protocol):
    """Structural contract required from a batch chunking service."""

    def chunk_documents(
        self,
        documents: tuple[Document, ...],
    ) -> BatchChunkingResult:
        """Chunk a collection of documents."""
        ...


class IngestionChunkingPipeline:
    """
    Coordinate document ingestion and chunking.

    Dependencies are injected to keep orchestration independent
    of concrete loader and chunking implementations.
    """

    def __init__(
        self,
        ingestor: _Ingestor,
        chunker: _Chunker,
    ) -> None:
        self.ingestor = ingestor
        self.chunker = chunker

    def run(self, source: str | Path) -> PipelineResult:
        """
        Execute ingestion followed by chunking.

        Unexpected exceptions escaping either stage are captured in
        PipelineResult. Completed stage reports are preserved.
        """
        source_path = Path(source).expanduser()
        started_at = perf_counter()

        ingestion_result: BatchIngestionResult | None = None
        chunking_result: BatchChunkingResult | None = None

        error_stage: str | None = None
        error_type: str | None = None
        error_message: str | None = None

        try:
            error_stage = "ingestion"
            ingestion_result = self.ingestor.ingest(source_path)

            error_stage = "chunking"
            chunking_result = self.chunker.chunk_documents(
                ingestion_result.documents,
            )

        except Exception as error:  # noqa: BLE001
            # Intentional orchestration-level failure boundary.
            # The underlying services isolate individual files and
            # documents. This boundary captures unexpected failures
            # escaping those services while preserving completed stages.
            # KeyboardInterrupt and SystemExit are not caught.
            error_type = type(error).__name__
            error_message = str(error)

        duration_seconds = perf_counter() - started_at

        status = self._determine_status(
            ingestion_result=ingestion_result,
            chunking_result=chunking_result,
            error_type=error_type,
        )

        return PipelineResult(
            source=source_path,
            status=status,
            ingestion_result=ingestion_result,
            chunking_result=chunking_result,
            duration_seconds=duration_seconds,
            error_stage=error_stage if error_type is not None else None,
            error_type=error_type,
            error_message=error_message,
        )

    @staticmethod
    def _determine_status(
        *,
        ingestion_result: BatchIngestionResult | None,
        chunking_result: BatchChunkingResult | None,
        error_type: str | None,
    ) -> PipelineStatus:
        """Determine the overall outcome from stage reports."""

        if error_type is not None:
            if chunking_result is not None and chunking_result.chunks_created:
                return PipelineStatus.PARTIAL_SUCCESS

            return PipelineStatus.FAILED

        if ingestion_result is None or chunking_result is None:
            return PipelineStatus.FAILED

        has_stage_failures = (
            ingestion_result.has_failures
            or chunking_result.has_failures
        )

        if not has_stage_failures:
            return PipelineStatus.SUCCESS

        if chunking_result.chunks_created > 0:
            return PipelineStatus.PARTIAL_SUCCESS

        return PipelineStatus.FAILED
