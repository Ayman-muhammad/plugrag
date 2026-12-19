
"""Unit tests for the reusable ingestion-to-chunking pipeline."""

from pathlib import Path

import pytest

from plugrag.application.chunking import BatchChunker
from plugrag.application.ingestion import (
    BatchIngestionResult,
    BatchIngestor,
    FileIngestionResult,
    IngestionStatus,
    build_default_loader_registry,
)
from plugrag.application.pipeline import (
    IngestionChunkingPipeline,
    PipelineStatus,
)
from plugrag.domain.models import Document


class FailingIngestor:
    """Test double that simulates an unexpected ingestion failure."""

    def ingest(self, source: str | Path) -> BatchIngestionResult:
        raise OSError("Simulated ingestion infrastructure failure.")


class FailingChunker:
    """Test double that simulates an unexpected chunking failure."""

    def chunk_documents(self, documents):
        raise RuntimeError("Simulated chunking infrastructure failure.")


class StaticIngestor:
    """Test double that returns a predetermined ingestion report."""

    def __init__(self, result: BatchIngestionResult) -> None:
        self.result = result

    def ingest(self, source: str | Path) -> BatchIngestionResult:
        return self.result


def test_pipeline_successfully_ingests_and_chunks_documents(
    tmp_path: Path,
) -> None:
    """Verify the complete pipeline using real application services."""

    source_file = tmp_path / "knowledge.txt"
    source_file.write_text(
        "Retrieval augmented generation connects retrieval with generation. "
        "Relevant documents provide context to language models. " * 5,
        encoding="utf-8",
    )

    pipeline = IngestionChunkingPipeline(
        ingestor=BatchIngestor(
            registry=build_default_loader_registry(),
        ),
        chunker=BatchChunker(),
    )

    result = pipeline.run(tmp_path)

    assert result.status is PipelineStatus.SUCCESS
    assert result.is_successful
    assert result.has_failures is False

    assert result.ingestion_result is not None
    assert result.ingestion_result.files_succeeded == 1
    assert result.documents_ingested == 1

    assert result.chunking_result is not None
    assert result.chunking_result.documents_succeeded == 1
    assert result.chunks_created > 0

    assert result.duration_seconds >= 0
    assert result.error_stage is None
    assert result.error_type is None
    assert result.error_message is None


def test_pipeline_preserves_ingestion_failure(
    tmp_path: Path,
) -> None:
    """Verify unexpected ingestion errors become pipeline results."""

    pipeline = IngestionChunkingPipeline(
        ingestor=FailingIngestor(),
        chunker=BatchChunker(),
    )

    result = pipeline.run(tmp_path)

    assert result.status is PipelineStatus.FAILED
    assert result.ingestion_result is None
    assert result.chunking_result is None

    assert result.error_stage == "ingestion"
    assert result.error_type == "OSError"
    assert result.error_message == (
        "Simulated ingestion infrastructure failure."
    )


def test_pipeline_preserves_ingestion_result_when_chunking_fails(
    tmp_path: Path,
) -> None:
    """Verify a chunking exception does not discard ingestion results."""

    source_file = tmp_path / "knowledge.txt"
    source_file.write_text(
        "This document should be ingested before chunking fails.",
        encoding="utf-8",
    )

    pipeline = IngestionChunkingPipeline(
        ingestor=BatchIngestor(
            registry=build_default_loader_registry(),
        ),
        chunker=FailingChunker(),
    )

    result = pipeline.run(tmp_path)

    assert result.status is PipelineStatus.FAILED
    assert result.ingestion_result is not None
    assert result.ingestion_result.documents_ingested == 1
    assert result.chunking_result is None

    assert result.error_stage == "chunking"
    assert result.error_type == "RuntimeError"
    assert result.error_message == (
        "Simulated chunking infrastructure failure."
    )


def test_pipeline_reports_partial_success_when_some_files_fail(
    tmp_path: Path,
) -> None:
    """Verify useful chunks survive alongside an ingestion failure."""

    document = Document(
        document_id="document-001",
        content="PlugRAG processes documents through independent stages.",
        source="knowledge.txt",
    )

    ingestion_result = BatchIngestionResult(
        source=tmp_path,
        files=(
            FileIngestionResult(
                source_path=tmp_path / "knowledge.txt",
                status=IngestionStatus.SUCCESS,
                documents=(document,),
                documents_extracted=1,
            ),
            FileIngestionResult(
                source_path=tmp_path / "broken.txt",
                status=IngestionStatus.FAILED,
                error_type="OSError",
                error_message="Unable to read file.",
            ),
        ),
    )

    pipeline = IngestionChunkingPipeline(
        ingestor=StaticIngestor(ingestion_result),
        chunker=BatchChunker(),
    )

    result = pipeline.run(tmp_path)

    assert result.status is PipelineStatus.PARTIAL_SUCCESS
    assert result.has_failures
    assert result.is_successful is False

    assert result.ingestion_result is not None
    assert result.ingestion_result.files_failed == 1
    assert result.ingestion_result.documents_ingested == 1

    assert result.chunking_result is not None
    assert result.chunking_result.documents_succeeded == 1
    assert result.chunks_created > 0


def test_pipeline_reports_failed_when_no_chunks_survive_failures(
    tmp_path: Path,
) -> None:
    """Verify failures without usable chunks produce FAILED status."""

    ingestion_result = BatchIngestionResult(
        source=tmp_path,
        files=(
            FileIngestionResult(
                source_path=tmp_path / "broken.txt",
                status=IngestionStatus.FAILED,
                error_type="OSError",
                error_message="Unable to read file.",
            ),
        ),
    )

    pipeline = IngestionChunkingPipeline(
        ingestor=StaticIngestor(ingestion_result),
        chunker=BatchChunker(),
    )

    result = pipeline.run(tmp_path)

    assert result.status is PipelineStatus.FAILED
    assert result.has_failures
    assert result.documents_ingested == 0
    assert result.chunks_created == 0

    assert result.chunking_result is not None
    assert result.chunking_result.documents_processed == 0


def test_pipeline_accepts_string_source_paths(tmp_path: Path) -> None:
    """Verify callers can supply either strings or Path objects."""

    source_file = tmp_path / "knowledge.txt"
    source_file.write_text(
        "A string path is also a valid pipeline input.",
        encoding="utf-8",
    )

    pipeline = IngestionChunkingPipeline(
        ingestor=BatchIngestor(
            registry=build_default_loader_registry(),
        ),
        chunker=BatchChunker(),
    )

    result = pipeline.run(str(tmp_path))

    assert result.status is PipelineStatus.SUCCESS
    assert result.source == tmp_path


def test_pipeline_result_rejects_negative_duration(tmp_path: Path) -> None:
    """Verify pipeline result duration validation."""

    from plugrag.application.pipeline import PipelineResult

    with pytest.raises(ValueError, match="cannot be negative"):
        PipelineResult(
            source=tmp_path,
            status=PipelineStatus.FAILED,
            ingestion_result=None,
            chunking_result=None,
            duration_seconds=-1.0,
        )
