
"""Tests for the ingestion-to-chunking-to-embedding pipeline."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from plugrag.application.embeddings import (
    BatchEmbeddingService,
    BatchEmbeddingStatus,
)
from plugrag.application.pipeline import (
    EmbeddingPipelineStatus,
    IngestionChunkingEmbeddingPipeline,
    PipelineResult,
    PipelineStatus,
)
from plugrag.domain.models import Chunk


class FakeProcessingPipeline:
    """Return a predefined processing report."""

    def __init__(self, result: PipelineResult) -> None:
        self.result = result
        self.received_source: Path | None = None

    def run(self, source: str | Path) -> PipelineResult:
        self.received_source = Path(source)
        return self.result


class FakeEmbeddingProvider:
    """Produce deterministic vectors without loading a real model."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [
            [float(index + 1), float(index + 2), float(index + 3)]
            for index, _ in enumerate(texts)
        ]


class FailingEmbeddingProvider:
    """Simulate an unavailable embedding provider."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("Embedding provider unavailable.")


class FakeEmbeddingService:
    """Return a predefined embedding report or raise an exception."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    def embed_chunks(self, chunks: tuple[Chunk, ...]):
        raise self.error


def make_chunk(
    chunk_id: str = "document-1_chunk_0",
    content: str = "PlugRAG builds retrieval systems.",
) -> Chunk:
    """Create a valid domain chunk for testing."""

    return Chunk(
        chunk_id=chunk_id,
        document_id="document-1",
        source="sample.txt",
        content=content,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
    )


def make_processing_result(
    chunks: tuple[Chunk, ...],
    *,
    status: PipelineStatus = PipelineStatus.SUCCESS,
    has_ingestion_failures: bool = False,
    has_chunking_failures: bool = False,
) -> PipelineResult:
    """Build a processing report using lightweight stage-result doubles."""

    ingestion_result = SimpleNamespace(
        documents_ingested=1 if chunks else 0,
        has_failures=has_ingestion_failures,
    )

    chunking_result = SimpleNamespace(
        chunks=chunks,
        chunks_created=len(chunks),
        has_failures=has_chunking_failures,
    )

    return PipelineResult(
        source=Path("data/sample"),
        status=status,
        ingestion_result=ingestion_result,
        chunking_result=chunking_result,
        duration_seconds=0.01,
    )


def make_embedding_service(
    provider: FakeEmbeddingProvider | FailingEmbeddingProvider | None = None,
) -> BatchEmbeddingService:
    """Build the real application service around a test provider."""

    return BatchEmbeddingService(
        embedder=provider or FakeEmbeddingProvider(),
        model_name="test-embedding-model",
    )


def test_pipeline_embeds_chunks_successfully() -> None:
    chunks = (
        make_chunk("chunk-1", "First document chunk."),
        make_chunk("chunk-2", "Second document chunk."),
    )

    processing = FakeProcessingPipeline(make_processing_result(chunks))
    embedding = make_embedding_service()

    pipeline = IngestionChunkingEmbeddingPipeline(
        processing_pipeline=processing,
        embedding_service=embedding,
    )

    result = pipeline.run("data/sample")

    assert result.status is EmbeddingPipelineStatus.SUCCESS
    assert result.documents_ingested == 1
    assert result.chunks_created == 2
    assert result.chunks_embedded == 2
    assert len(result.embedded_chunks) == 2
    assert result.has_failures is False
    assert result.is_successful is True
    assert result.embedding_result is not None
    assert result.embedding_result.status is BatchEmbeddingStatus.SUCCESS
    assert result.source == Path("data/sample")
    assert processing.received_source == Path("data/sample")


def test_pipeline_preserves_processing_result() -> None:
    chunks = (make_chunk(),)
    processing_result = make_processing_result(chunks)

    pipeline = IngestionChunkingEmbeddingPipeline(
        processing_pipeline=FakeProcessingPipeline(processing_result),
        embedding_service=make_embedding_service(),
    )

    result = pipeline.run("data/sample")

    assert result.processing_result is processing_result
    assert result.embedding_result is not None
    assert result.embedding_result.embedded_chunks[0].chunk is chunks[0]


def test_pipeline_preserves_chunk_order() -> None:
    chunks = (
        make_chunk("chunk-1", "First chunk."),
        make_chunk("chunk-2", "Second chunk."),
        make_chunk("chunk-3", "Third chunk."),
    )

    pipeline = IngestionChunkingEmbeddingPipeline(
        processing_pipeline=FakeProcessingPipeline(
            make_processing_result(chunks)
        ),
        embedding_service=make_embedding_service(),
    )

    result = pipeline.run("data/sample")

    assert tuple(
        embedded.chunk_id for embedded in result.embedded_chunks
    ) == ("chunk-1", "chunk-2", "chunk-3")


def test_pipeline_preserves_partial_processing_success() -> None:
    chunks = (make_chunk(),)

    processing_result = make_processing_result(
        chunks,
        status=PipelineStatus.PARTIAL_SUCCESS,
        has_ingestion_failures=True,
    )

    pipeline = IngestionChunkingEmbeddingPipeline(
        processing_pipeline=FakeProcessingPipeline(processing_result),
        embedding_service=make_embedding_service(),
    )

    result = pipeline.run("data/sample")

    assert result.status is EmbeddingPipelineStatus.PARTIAL_SUCCESS
    assert result.chunks_embedded == 1
    assert result.has_failures is True


def test_pipeline_reports_embedding_provider_failure() -> None:
    chunks = (make_chunk(),)

    pipeline = IngestionChunkingEmbeddingPipeline(
        processing_pipeline=FakeProcessingPipeline(
            make_processing_result(chunks)
        ),
        embedding_service=make_embedding_service(
            FailingEmbeddingProvider()
        ),
    )

    result = pipeline.run("data/sample")

    assert result.status is EmbeddingPipelineStatus.FAILED
    assert result.processing_result is not None
    assert result.embedding_result is not None
    assert result.embedding_result.status is BatchEmbeddingStatus.FAILED
    assert result.chunks_embedded == 0
    assert result.has_failures is True


def test_pipeline_reports_partial_embedding_failure() -> None:
    chunks = (
        make_chunk("chunk-1", "First chunk."),
        make_chunk("chunk-2", "Second chunk."),
    )

    class PartiallyInvalidProvider:
        def embed(self, texts: list[str]) -> list[list[float]]:
            return [
                [0.1, 0.2, 0.3],
                [float("nan"), 0.2, 0.3],
            ]

    pipeline = IngestionChunkingEmbeddingPipeline(
        processing_pipeline=FakeProcessingPipeline(
            make_processing_result(chunks)
        ),
        embedding_service=make_embedding_service(
            PartiallyInvalidProvider()
        ),
    )

    result = pipeline.run("data/sample")

    assert result.status is EmbeddingPipelineStatus.PARTIAL_SUCCESS
    assert result.chunks_embedded == 1
    assert result.embedding_result is not None
    assert result.embedding_result.chunks_failed == 1
    assert result.has_failures is True


def test_pipeline_skips_embedding_when_no_chunks_are_created() -> None:
    processing_result = make_processing_result(())

    pipeline = IngestionChunkingEmbeddingPipeline(
        processing_pipeline=FakeProcessingPipeline(processing_result),
        embedding_service=make_embedding_service(),
    )

    result = pipeline.run("data/empty")

    assert result.status is EmbeddingPipelineStatus.SKIPPED
    assert result.chunks_created == 0
    assert result.chunks_embedded == 0
    assert result.embedding_result is not None
    assert result.embedding_result.status is BatchEmbeddingStatus.SKIPPED
    assert result.has_failures is False


def test_pipeline_reports_failed_processing_without_chunks() -> None:
    processing_result = make_processing_result(
        (),
        status=PipelineStatus.FAILED,
        has_ingestion_failures=True,
    )

    pipeline = IngestionChunkingEmbeddingPipeline(
        processing_pipeline=FakeProcessingPipeline(processing_result),
        embedding_service=make_embedding_service(),
    )

    result = pipeline.run("data/broken")

    assert result.status is EmbeddingPipelineStatus.FAILED
    assert result.processing_result is processing_result
    assert result.embedding_result is not None
    assert result.embedding_result.status is BatchEmbeddingStatus.SKIPPED
    assert result.has_failures is True


def test_pipeline_captures_unexpected_processing_exception() -> None:
    class FailingProcessingPipeline:
        def run(self, source: str | Path) -> PipelineResult:
            raise RuntimeError("Unexpected processing failure.")

    pipeline = IngestionChunkingEmbeddingPipeline(
        processing_pipeline=FailingProcessingPipeline(),
        embedding_service=make_embedding_service(),
    )

    result = pipeline.run("data/sample")

    assert result.status is EmbeddingPipelineStatus.FAILED
    assert result.processing_result is None
    assert result.embedding_result is None
    assert result.error_stage == "ingestion_and_chunking"
    assert result.error_type == "RuntimeError"
    assert result.error_message == "Unexpected processing failure."


def test_pipeline_preserves_processing_result_when_embedding_raises() -> None:
    chunks = (make_chunk(),)
    processing_result = make_processing_result(chunks)

    pipeline = IngestionChunkingEmbeddingPipeline(
        processing_pipeline=FakeProcessingPipeline(processing_result),
        embedding_service=FakeEmbeddingService(
            RuntimeError("Unexpected embedding orchestration failure.")
        ),
    )

    result = pipeline.run("data/sample")

    assert result.status is EmbeddingPipelineStatus.FAILED
    assert result.processing_result is processing_result
    assert result.embedding_result is None
    assert result.error_stage == "embedding"
    assert result.error_type == "RuntimeError"


def test_pipeline_records_non_negative_duration() -> None:
    pipeline = IngestionChunkingEmbeddingPipeline(
        processing_pipeline=FakeProcessingPipeline(
            make_processing_result((make_chunk(),))
        ),
        embedding_service=make_embedding_service(),
    )

    result = pipeline.run("data/sample")

    assert result.duration_seconds >= 0


def test_pipeline_rejects_non_finite_result_duration() -> None:
    with pytest.raises(ValueError, match="finite"):
        from plugrag.application.pipeline import EmbeddingPipelineResult

        EmbeddingPipelineResult(
            source=Path("data/sample"),
            status=EmbeddingPipelineStatus.SUCCESS,
            processing_result=None,
            embedding_result=None,
            duration_seconds=float("nan"),
        )
