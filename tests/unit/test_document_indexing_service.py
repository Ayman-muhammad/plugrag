"""Tests for the single-document indexing application service."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from plugrag.application.ingestion.document_indexing_result import (
    DocumentIndexingStatus,
)
from plugrag.application.ingestion.document_indexing_service import (
    DocumentIndexingService,
)
from plugrag.application.pipeline import EmbeddingPipelineStatus
from plugrag.domain.models import Chunk, EmbeddedChunk


def make_embedded_chunk(
    chunk_id: str = "chunk-1",
    source_path: str | None = None,
) -> EmbeddedChunk:
    """Create a valid embedded chunk with optional ingestion provenance."""

    content = f"Content for {chunk_id}."
    metadata = {}

    if source_path is not None:
        metadata["ingestion"] = {"source_path": source_path}

    chunk = Chunk(
        chunk_id=chunk_id,
        document_id=f"document-{chunk_id}",
        source="sample.txt",
        content=content,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
        metadata=metadata,
    )

    return EmbeddedChunk(
        chunk=chunk,
        vector=(1.0, 0.0, 0.0),
        model_name="test-model",
    )


class FakePipeline:
    """Return a predefined pipeline result."""

    def __init__(
        self,
        result=None,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.received_path: Path | None = None

    def run(self, source: str | Path):
        self.received_path = Path(source)

        if self.error is not None:
            raise self.error

        return self.result


class FakeVectorStoreService:
    """Record persistence and cleanup calls."""

    def __init__(
        self,
        indexed_count: int | None = None,
        index_error: Exception | None = None,
        cleanup_error: Exception | None = None,
    ) -> None:
        self.indexed_count = indexed_count
        self.index_error = index_error
        self.cleanup_error = cleanup_error
        self.received_chunks = None
        self.deleted_source_paths: list[str] = []

    def index_chunks(self, chunks) -> int:
        self.received_chunks = chunks

        if self.index_error is not None:
            raise self.index_error

        if self.indexed_count is not None:
            return self.indexed_count

        return len(chunks)

    def delete_source_path(self, source_path: str) -> None:
        self.deleted_source_paths.append(source_path)

        if self.cleanup_error is not None:
            raise self.cleanup_error


def make_pipeline_result(
    embedded_chunks: tuple[EmbeddedChunk, ...] = (),
    *,
    chunks_created: int | None = None,
    has_failures: bool = False,
    status: EmbeddingPipelineStatus | None = None,
    error_type: str | None = None,
):
    """Build the result shape consumed by the indexing service."""

    if status is None:
        status = (
            EmbeddingPipelineStatus.PARTIAL_SUCCESS
            if has_failures
            else (
                EmbeddingPipelineStatus.SUCCESS
                if embedded_chunks
                else EmbeddingPipelineStatus.SKIPPED
            )
        )

    return SimpleNamespace(
        embedded_chunks=embedded_chunks,
        chunks_created=(
            len(embedded_chunks)
            if chunks_created is None
            else chunks_created
        ),
        has_failures=has_failures,
        status=status,
        error_type=error_type,
    )


def make_service(
    pipeline,
    vector_store_service=None,
    remove_file=None,
):
    """Construct the service with controllable test dependencies."""

    return DocumentIndexingService(
        pipeline=pipeline,
        vector_store_service=(
            vector_store_service or FakeVectorStoreService()
        ),
        remove_file=remove_file or (lambda path: None),
    )


def test_indexes_all_embedded_chunks(tmp_path: Path) -> None:
    source_path = tmp_path / "document.txt"
    chunks = (
        make_embedded_chunk("chunk-1"),
        make_embedded_chunk("chunk-2"),
    )
    pipeline = FakePipeline(make_pipeline_result(chunks))
    vector_store = FakeVectorStoreService()

    service = make_service(pipeline, vector_store)
    result = service.index_file(source_path)

    assert result.status is DocumentIndexingStatus.INDEXED
    assert result.chunks_created == 2
    assert result.chunks_embedded == 2
    assert result.chunks_indexed == 2
    assert vector_store.received_chunks == chunks
    assert pipeline.received_path == source_path.resolve()


def test_indexes_successful_chunks_from_partial_pipeline_result(
    tmp_path: Path,
) -> None:
    chunks = (make_embedded_chunk(),)
    pipeline = FakePipeline(
        make_pipeline_result(
            chunks,
            chunks_created=2,
            has_failures=True,
            status=EmbeddingPipelineStatus.PARTIAL_SUCCESS,
        )
    )
    vector_store = FakeVectorStoreService()

    result = make_service(pipeline, vector_store).index_file(
        tmp_path / "document.txt"
    )

    assert result.status is DocumentIndexingStatus.PARTIAL_SUCCESS
    assert result.chunks_created == 2
    assert result.chunks_embedded == 1
    assert result.chunks_indexed == 1


def test_removes_file_when_no_chunks_are_embedded(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "empty.txt"
    removed_paths: list[Path] = []

    pipeline = FakePipeline(make_pipeline_result())
    service = make_service(
        pipeline,
        remove_file=removed_paths.append,
    )

    result = service.index_file(source_path)

    assert result.status is DocumentIndexingStatus.SKIPPED
    assert result.chunks_indexed == 0
    assert removed_paths == [source_path.resolve()]


def test_no_chunks_with_pipeline_failures_returns_failed(
    tmp_path: Path,
) -> None:
    removed_paths: list[Path] = []
    pipeline = FakePipeline(
        make_pipeline_result(
            has_failures=True,
            status=EmbeddingPipelineStatus.FAILED,
            error_type="RuntimeError",
        )
    )

    result = make_service(
        pipeline,
        remove_file=removed_paths.append,
    ).index_file(tmp_path / "failed.txt")

    assert result.status is DocumentIndexingStatus.FAILED
    assert result.error_stage == "processing_pipeline"
    assert result.error_type == "RuntimeError"
    assert len(removed_paths) == 1


def test_pipeline_exception_is_captured_and_file_is_removed(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "failed.txt"
    removed_paths: list[Path] = []
    pipeline = FakePipeline(error=RuntimeError("private diagnostic"))

    result = make_service(
        pipeline,
        remove_file=removed_paths.append,
    ).index_file(source_path)

    assert result.status is DocumentIndexingStatus.FAILED
    assert result.error_stage == "processing_pipeline"
    assert result.error_type == "RuntimeError"
    assert not hasattr(result, "error_message")
    assert removed_paths == [source_path.resolve()]


def test_vector_indexing_failure_attempts_both_cleanup_operations(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "document.txt"
    chunks = (make_embedded_chunk(),)
    pipeline = FakePipeline(make_pipeline_result(chunks))
    vector_store = FakeVectorStoreService(
        index_error=RuntimeError("index failure")
    )
    removed_paths: list[Path] = []

    result = make_service(
        pipeline,
        vector_store,
        removed_paths.append,
    ).index_file(source_path)

    resolved_path = str(source_path.resolve())

    assert result.status is DocumentIndexingStatus.FAILED
    assert result.error_stage == "vector_indexing"
    assert result.error_type == "RuntimeError"
    assert vector_store.deleted_source_paths == [resolved_path]
    assert removed_paths == [source_path.resolve()]


def test_vector_cleanup_failure_retains_source_file_for_recovery(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "document.txt"
    chunks = (make_embedded_chunk(),)
    vector_store = FakeVectorStoreService(
        index_error=RuntimeError("primary failure"),
        cleanup_error=OSError("cleanup failure"),
    )
    removed_paths: list[Path] = []

    result = make_service(
        FakePipeline(make_pipeline_result(chunks)),
        vector_store,
        removed_paths.append,
    ).index_file(source_path)

    assert result.error_type == "RuntimeError"
    assert result.vector_cleanup_error_type == "OSError"
    assert result.file_cleanup_error_type is None
    assert removed_paths == []


def test_file_cleanup_failure_is_recorded_without_masking_primary_error(
    tmp_path: Path,
) -> None:
    chunks = (make_embedded_chunk(),)
    vector_store = FakeVectorStoreService(
        index_error=RuntimeError("primary failure")
    )

    def failing_remove(path: Path) -> None:
        raise OSError("file removal failure")

    result = make_service(
        FakePipeline(make_pipeline_result(chunks)),
        vector_store,
        failing_remove,
    ).index_file(tmp_path / "document.txt")

    assert result.status is DocumentIndexingStatus.FAILED
    assert result.error_type == "RuntimeError"
    assert result.file_cleanup_error_type == "OSError"


def test_file_cleanup_failure_after_empty_processing_is_reported(
    tmp_path: Path,
) -> None:
    def failing_remove(path: Path) -> None:
        raise OSError("file removal failure")

    result = make_service(
        FakePipeline(make_pipeline_result()),
        remove_file=failing_remove,
    ).index_file(tmp_path / "empty.txt")

    assert result.status is DocumentIndexingStatus.FAILED
    assert result.file_cleanup_error_type == "OSError"


def test_unexpected_indexed_count_triggers_rollback(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "document.txt"
    chunks = (make_embedded_chunk(),)
    vector_store = FakeVectorStoreService(indexed_count=0)
    removed_paths: list[Path] = []

    result = make_service(
        FakePipeline(make_pipeline_result(chunks)),
        vector_store,
        removed_paths.append,
    ).index_file(source_path)

    assert result.status is DocumentIndexingStatus.FAILED
    assert result.error_stage == "vector_indexing"
    assert result.error_type == "RuntimeError"
    assert vector_store.deleted_source_paths == [
        str(source_path.resolve())
    ]
    assert removed_paths == [source_path.resolve()]


def test_constructor_rejects_non_callable_file_remover() -> None:
    with pytest.raises(TypeError, match="must be callable"):
        DocumentIndexingService(
            pipeline=FakePipeline(make_pipeline_result()),
            vector_store_service=FakeVectorStoreService(),
            remove_file=None,
        )


def test_successful_indexing_does_not_remove_file(
    tmp_path: Path,
) -> None:
    removed_paths: list[Path] = []
    chunks = (make_embedded_chunk(),)

    result = make_service(
        FakePipeline(make_pipeline_result(chunks)),
        remove_file=removed_paths.append,
    ).index_file(tmp_path / "document.txt")

    assert result.status is DocumentIndexingStatus.INDEXED
    assert removed_paths == []


def test_uses_exact_resolved_source_path_for_vector_rollback(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "nested" / ".." / "document.txt"
    chunks = (make_embedded_chunk(),)
    vector_store = FakeVectorStoreService(
        index_error=RuntimeError("index failure")
    )

    make_service(
        FakePipeline(make_pipeline_result(chunks)),
        vector_store,
    ).index_file(source_path)

    assert vector_store.deleted_source_paths == [
        str(source_path.resolve())
    ]