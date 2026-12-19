
"""Integration tests for the ingestion-to-chunking application workflow."""

from pathlib import Path

from plugrag.application.chunking import (
    BatchChunker,
    ChunkingStatus,
)
from plugrag.application.chunking.character_chunker import CharacterChunker
from plugrag.application.ingestion import (
    BatchIngestor,
    IngestionStatus,
    build_default_loader_registry,
)


def test_ingestion_documents_can_be_chunked_with_provenance(
    tmp_path: Path,
) -> None:
    """Verify that extracted documents retain provenance after chunking."""

    source_file = tmp_path / "knowledge.txt"
    source_content = (
        "Retrieval-Augmented Generation combines retrieval and generation. "
        "A retriever finds relevant knowledge, and a language model uses "
        "the retrieved context to produce a grounded response. "
    ) * 5

    source_file.write_text(source_content, encoding="utf-8")

    ingestor = BatchIngestor(
        registry=build_default_loader_registry(),
    )

    ingestion_result = ingestor.ingest(tmp_path)

    assert ingestion_result.files_discovered == 1
    assert ingestion_result.files_succeeded == 1
    assert ingestion_result.files_failed == 0
    assert ingestion_result.documents_ingested == 1

    chunker = BatchChunker(
        chunker=CharacterChunker(
            chunk_size=120,
            chunk_overlap=20,
        ),
    )

    chunking_result = chunker.chunk_documents(
        ingestion_result.documents,
    )

    assert chunking_result.documents_processed == 1
    assert chunking_result.documents_succeeded == 1
    assert chunking_result.documents_failed == 0
    assert chunking_result.chunks_created > 1

    original_document = ingestion_result.documents[0]
    document_result = chunking_result.documents[0]

    assert document_result.status is ChunkingStatus.SUCCESS
    assert document_result.document_id == original_document.document_id
    assert document_result.source == original_document.source

    for chunk in chunking_result.chunks:
        assert chunk.document_id == original_document.document_id
        assert chunk.source == original_document.source
        assert chunk.content
        assert chunk.start_char >= 0
        assert chunk.end_char > chunk.start_char
        assert chunk.metadata == original_document.metadata
        assert chunk.metadata["ingestion"]["source_name"] == "knowledge.txt"


def test_duplicate_documents_are_removed_before_chunking(
    tmp_path: Path,
) -> None:
    """Verify that ingestion deduplication controls chunking input."""

    content = "This is an identical document used for duplicate detection."

    (tmp_path / "01_original.txt").write_text(
        content,
        encoding="utf-8",
    )
    (tmp_path / "02_duplicate.txt").write_text(
        content,
        encoding="utf-8",
    )

    ingestor = BatchIngestor(
        registry=build_default_loader_registry(),
    )

    ingestion_result = ingestor.ingest(tmp_path)

    assert ingestion_result.files_discovered == 2
    assert ingestion_result.documents_extracted == 2
    assert ingestion_result.documents_ingested == 1
    assert ingestion_result.duplicates_skipped == 1

    chunking_result = BatchChunker().chunk_documents(
        ingestion_result.documents,
    )

    assert chunking_result.documents_processed == 1
    assert chunking_result.documents_succeeded == 1
    assert chunking_result.chunks_created == 1


def test_unsupported_files_do_not_prevent_successful_chunking(
    tmp_path: Path,
) -> None:
    """Verify that unsupported files are skipped without blocking the batch."""

    (tmp_path / "knowledge.txt").write_text(
        "PlugRAG separates ingestion from chunking.",
        encoding="utf-8",
    )
    (tmp_path / "unsupported.bin").write_bytes(b"\x00\x01\x02")

    ingestor = BatchIngestor(
        registry=build_default_loader_registry(),
    )

    ingestion_result = ingestor.ingest(tmp_path)

    assert ingestion_result.files_discovered == 2
    assert ingestion_result.files_succeeded == 1
    assert ingestion_result.files_skipped == 1
    assert ingestion_result.files_failed == 0

    skipped_results = [
        result
        for result in ingestion_result.files
        if result.status is IngestionStatus.SKIPPED
    ]

    assert len(skipped_results) == 1

    chunking_result = BatchChunker().chunk_documents(
        ingestion_result.documents,
    )

    assert chunking_result.documents_processed == 1
    assert chunking_result.documents_succeeded == 1
    assert chunking_result.documents_failed == 0
