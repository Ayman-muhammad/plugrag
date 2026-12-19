
"""
Reusable ingestion-to-chunking-to-embedding application pipeline.

This service composes two existing application services:

    1. IngestionChunkingPipeline:
       Discovers files, loads documents, filters duplicates, and chunks
       the retained documents.

    2. BatchEmbeddingService:
       Generates and validates embeddings for the resulting chunks.

Responsibilities:
    - Coordinate the processing and embedding stages.
    - Preserve both stage-specific result reports.
    - Measure total execution duration.
    - Report unexpected orchestration errors.
    - Determine the overall execution status.

This service does not implement document loading, chunking,
embedding inference, or vector storage.
"""

from pathlib import Path
from time import perf_counter
from typing import Protocol

from plugrag.application.embeddings import (
    BatchEmbeddingResult,
)
from plugrag.application.pipeline.embedding_pipeline_result import (
    EmbeddingPipelineResult,
    EmbeddingPipelineStatus,
)
from plugrag.application.pipeline.pipeline_result import (
    PipelineResult,
    PipelineStatus,
)
from plugrag.domain.models import Chunk


class _ProcessingPipeline(Protocol):
    """Structural contract for the ingestion-to-chunking pipeline."""

    def run(self, source: str | Path) -> PipelineResult:
        """Execute document ingestion and chunking."""
        ...


class _EmbeddingService(Protocol):
    """Structural contract for the batch embedding application service."""

    def embed_chunks(
        self,
        chunks: tuple[Chunk, ...],
    ) -> BatchEmbeddingResult:
        """Generate embeddings for an ordered collection of chunks."""
        ...


class IngestionChunkingEmbeddingPipeline:
    """
    Coordinate ingestion, chunking, and embedding.

    Dependencies are injected to keep the orchestrator independent
    of concrete infrastructure implementations.

    Example:
        pipeline = IngestionChunkingEmbeddingPipeline(
            processing_pipeline=processing_pipeline,
            embedding_service=embedding_service,
        )

        result = pipeline.run("data/sample_documents")

    The returned result retains the original processing report and
    embedding report for detailed inspection.
    """

    def __init__(
        self,
        processing_pipeline: _ProcessingPipeline,
        embedding_service: _EmbeddingService,
    ) -> None:
        self._processing_pipeline = processing_pipeline
        self._embedding_service = embedding_service

    def run(self, source: str | Path) -> EmbeddingPipelineResult:
        """
        Execute the complete ingestion-to-embedding workflow.

        Processing always runs before embedding.

        If processing produces no chunks, the embedding service receives
        an empty tuple. The existing BatchEmbeddingService reports this
        as SKIPPED without calling the embedding provider.

        Unexpected exceptions are captured at the orchestration boundary.
        Completed stage reports are preserved.

        Args:
            source:
                A file or directory to process.

        Returns:
            A combined execution report.
        """

        source_path = Path(source).expanduser()
        started_at = perf_counter()

        processing_result: PipelineResult | None = None
        embedding_result: BatchEmbeddingResult | None = None

        error_stage: str | None = None
        error_type: str | None = None
        error_message: str | None = None

        try:
            error_stage = "ingestion_and_chunking"

            processing_result = self._processing_pipeline.run(source_path)

            error_stage = "embedding"

            embedding_result = self._embedding_service.embed_chunks(
                processing_result.chunks,
            )

        except Exception as error:  # noqa: BLE001
            # Intentional orchestration-level failure boundary.
            #
            # The underlying application services already isolate
            # individual files, documents, and embedding-provider errors.
            # This boundary captures unexpected failures escaping those
            # services while preserving completed stage reports.
            #
            # KeyboardInterrupt and SystemExit are intentionally not caught.
            error_type = type(error).__name__
            error_message = str(error)

        duration_seconds = perf_counter() - started_at

        status = self._determine_status(
            processing_result=processing_result,
            embedding_result=embedding_result,
            error_type=error_type,
        )

        return EmbeddingPipelineResult(
            source=source_path,
            status=status,
            processing_result=processing_result,
            embedding_result=embedding_result,
            duration_seconds=duration_seconds,
            error_stage=error_stage if error_type is not None else None,
            error_type=error_type,
            error_message=error_message,
        )

    @staticmethod
    def _determine_status(
        *,
        processing_result: PipelineResult | None,
        embedding_result: BatchEmbeddingResult | None,
        error_type: str | None,
    ) -> EmbeddingPipelineStatus:
        """
        Determine the overall outcome from the available stage reports.

        Rules:
            SUCCESS:
                Processing and embedding completed without failures.

            PARTIAL_SUCCESS:
                At least one chunk was embedded, but another operation
                failed or the processing stage reported partial success.

            FAILED:
                An unexpected error or stage failure occurred and no
                chunks were successfully embedded.

            SKIPPED:
                Processing completed successfully but produced no chunks,
                so embedding was not necessary.
        """

        successfully_embedded = (
            embedding_result.chunks_embedded
            if embedding_result is not None
            else 0
        )

        if error_type is not None:
            if successfully_embedded > 0:
                return EmbeddingPipelineStatus.PARTIAL_SUCCESS

            return EmbeddingPipelineStatus.FAILED

        if processing_result is None:
            return EmbeddingPipelineStatus.FAILED

        if processing_result.status is PipelineStatus.FAILED:
            if successfully_embedded > 0:
                return EmbeddingPipelineStatus.PARTIAL_SUCCESS

            return EmbeddingPipelineStatus.FAILED

        if embedding_result is None:
            return EmbeddingPipelineStatus.FAILED

        if (
            processing_result.chunks_created == 0
            and embedding_result.chunks_embedded == 0
            and not processing_result.has_failures
            and not embedding_result.has_failures
            and embedding_result.total_chunks == 0
        ):
            return EmbeddingPipelineStatus.SKIPPED

        has_stage_failures = (
            processing_result.has_failures
            or embedding_result.has_failures
            or processing_result.status is PipelineStatus.PARTIAL_SUCCESS
        )

        if not has_stage_failures:
            return EmbeddingPipelineStatus.SUCCESS

        if successfully_embedded > 0:
            return EmbeddingPipelineStatus.PARTIAL_SUCCESS

        return EmbeddingPipelineStatus.FAILED
