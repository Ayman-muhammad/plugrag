"""Application service for indexing one previously stored document."""

import logging
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

from plugrag.application.ingestion.document_indexing_result import (
    DocumentIndexingResult,
    DocumentIndexingStatus,
)
from plugrag.application.pipeline import (
    EmbeddingPipelineStatus,
    IngestionChunkingEmbeddingPipeline,
)
from plugrag.application.retrieval.vector_store_service import VectorStoreService

logger = logging.getLogger(__name__)


class DocumentIndexingService:
    """
    Coordinate processing, embedding, vector persistence, and cleanup.

    The service handles one stored file per invocation. Callers can
    therefore isolate failures between multiple uploaded files.

    Dependencies:
        pipeline:
            Existing ingestion, chunking, and embedding pipeline.
        vector_store_service:
            Application-level vector persistence abstraction.
        remove_file:
            Storage-owned operation that removes a stored file.
    """

    def __init__(
        self,
        pipeline: IngestionChunkingEmbeddingPipeline,
        vector_store_service: VectorStoreService,
        remove_file: Callable[[Path], None],
    ) -> None:
        if not callable(remove_file):
            raise TypeError("remove_file must be callable.")

        self._pipeline = pipeline
        self._vector_store_service = vector_store_service
        self._remove_file = remove_file

    def index_file(self, stored_path: str | Path) -> DocumentIndexingResult:
        """
        Process and index one previously stored file.

        Successfully embedded chunks are indexed even when another
        processing or embedding operation failed.

        If no chunks are embedded, the stored file is removed.

        If vector indexing raises an exception, source-path cleanup
        is attempted before stored-file cleanup. The stored file is
        removed only when vector cleanup succeeds. If vector cleanup
        fails, the source file is retained for recovery.
        """

        source_path = Path(stored_path).expanduser().resolve()
        started_at = perf_counter()

        chunks_created = 0
        chunks_embedded = 0
        chunks_indexed = 0

        try:
            pipeline_result = self._pipeline.run(source_path)

        except Exception as error:  # noqa: BLE001
            file_cleanup_error_type = self._remove_stored_file(source_path)

            return DocumentIndexingResult(
                status=DocumentIndexingStatus.FAILED,
                chunks_created=chunks_created,
                chunks_embedded=chunks_embedded,
                chunks_indexed=chunks_indexed,
                duration_seconds=perf_counter() - started_at,
                error_stage="processing_pipeline",
                error_type=type(error).__name__,
                file_cleanup_error_type=file_cleanup_error_type,
            )

        chunks_created = pipeline_result.chunks_created
        embedded_chunks = pipeline_result.embedded_chunks
        chunks_embedded = len(embedded_chunks)

        if not embedded_chunks:
            file_cleanup_error_type = self._remove_stored_file(source_path)

            status = (
                DocumentIndexingStatus.FAILED
                if pipeline_result.has_failures or file_cleanup_error_type
                else DocumentIndexingStatus.SKIPPED
            )

            return DocumentIndexingResult(
                status=status,
                chunks_created=chunks_created,
                chunks_embedded=0,
                chunks_indexed=0,
                duration_seconds=perf_counter() - started_at,
                error_stage=(
                    "processing_pipeline"
                    if pipeline_result.has_failures
                    else None
                ),
                error_type=pipeline_result.error_type,
                file_cleanup_error_type=file_cleanup_error_type,
            )

        try:
            chunks_indexed = self._vector_store_service.index_chunks(
                embedded_chunks
            )

            if chunks_indexed != chunks_embedded:
                raise RuntimeError(
                    "Vector persistence returned an unexpected indexed count."
                )

        except Exception as error:  # noqa: BLE001
            vector_cleanup_error_type = self._delete_indexed_source(source_path)

            # The source file is a recovery artifact when rollback fails.
            # Deleting it could make partially persisted vectors difficult
            # to reconcile or reprocess.
            if vector_cleanup_error_type is None:
                file_cleanup_error_type = self._remove_stored_file(
                    source_path
                )
            else:
                file_cleanup_error_type = None

                logger.warning(
                    (
                        "Document indexing rollback failed; "
                        "the original source file was retained for recovery."
                    ),
                    extra={
                        "event": "document_indexing_rollback_failed",
                        "error_type": vector_cleanup_error_type,
                        "stored_filename": source_path.name,
                    },
                )

            return DocumentIndexingResult(
                status=DocumentIndexingStatus.FAILED,
                chunks_created=chunks_created,
                chunks_embedded=chunks_embedded,
                chunks_indexed=0,
                duration_seconds=perf_counter() - started_at,
                error_stage="vector_indexing",
                error_type=type(error).__name__,
                vector_cleanup_error_type=vector_cleanup_error_type,
                file_cleanup_error_type=file_cleanup_error_type,
            )

        status = (
            DocumentIndexingStatus.PARTIAL_SUCCESS
            if pipeline_result.has_failures
            or pipeline_result.status is EmbeddingPipelineStatus.PARTIAL_SUCCESS
            else DocumentIndexingStatus.INDEXED
        )

        return DocumentIndexingResult(
            status=status,
            chunks_created=chunks_created,
            chunks_embedded=chunks_embedded,
            chunks_indexed=chunks_indexed,
            duration_seconds=perf_counter() - started_at,
        )

    def _delete_indexed_source(self, source_path: Path) -> str | None:
        """Attempt vector cleanup without replacing the primary failure."""

        try:
            self._vector_store_service.delete_source_path(str(source_path))
        except Exception as error:  # noqa: BLE001
            return type(error).__name__

        return None

    def _remove_stored_file(self, source_path: Path) -> str | None:
        """Attempt stored-file cleanup and return its error type if needed."""

        try:
            self._remove_file(source_path)
        except Exception as error:  # noqa: BLE001
            return type(error).__name__

        return None
