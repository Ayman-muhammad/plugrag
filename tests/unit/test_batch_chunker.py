
import pytest

from plugrag.application.chunking import (
    BatchChunker,
    CharacterChunker,
    ChunkingStatus,
)
from plugrag.domain.models import Chunk, Document


def create_document(
    document_id: str,
    content: str = "A" * 1200,
) -> Document:
    return Document(
        document_id=document_id,
        content=content,
        source=f"{document_id}.txt",
        metadata={"author": "PlugRAG"},
    )


def create_chunk(document: Document) -> Chunk:
    return Chunk(
        chunk_id=f"{document.document_id}_chunk_0",
        document_id=document.document_id,
        source=document.source,
        content=document.content,
        chunk_index=0,
        start_char=0,
        end_char=len(document.content),
        metadata=document.metadata.copy(),
    )


class FailingChunker:
    """Test double that deliberately fails for one document."""

    def chunk_document(self, document: Document) -> list[Chunk]:
        if document.document_id == "doc_fail":
            raise RuntimeError("Simulated chunking failure.")

        return [create_chunk(document)]


class EmptyChunker:
    """Test double that returns no chunks."""

    def chunk_document(self, document: Document) -> list[Chunk]:
        return []


class InvalidOutputChunker:
    """Test double that violates the chunker output contract."""

    def chunk_document(self, document: Document) -> list[Chunk]:
        return ["not-a-chunk"]


class InvalidContainerChunker:
    """Test double that returns the wrong container type."""

    def chunk_document(self, document: Document) -> list[Chunk]:
        return (create_chunk(document),)


def test_batch_chunker_processes_multiple_documents():
    documents = [
        create_document("doc001"),
        create_document("doc002"),
    ]

    result = BatchChunker().chunk_documents(documents)

    assert result.documents_processed == 2
    assert result.documents_succeeded == 2
    assert result.documents_failed == 0
    assert result.documents_skipped == 0


def test_batch_chunker_uses_default_character_chunker():
    document = create_document("doc001")

    result = BatchChunker().chunk_documents([document])

    assert result.documents_succeeded == 1
    assert result.chunks_created == 3


def test_batch_chunker_accepts_custom_chunker():
    document = create_document("doc001")

    result = BatchChunker(
        chunker=CharacterChunker(
            chunk_size=300,
            chunk_overlap=50,
        )
    ).chunk_documents([document])

    assert result.chunks_created == 5


def test_batch_chunker_aggregates_chunks():
    documents = [
        create_document("doc001"),
        create_document("doc002"),
    ]

    result = BatchChunker().chunk_documents(documents)

    assert len(result.chunks) == result.chunks_created
    assert result.chunks_created == 6


def test_chunking_preserves_document_identity():
    document = create_document("doc001")

    result = BatchChunker().chunk_documents([document])

    assert all(
        chunk.document_id == document.document_id
        for chunk in result.chunks
    )


def test_chunking_preserves_source_and_metadata():
    document = create_document("doc001")

    result = BatchChunker().chunk_documents([document])

    for chunk in result.chunks:
        assert chunk.source == document.source
        assert chunk.metadata["author"] == "PlugRAG"


def test_chunking_preserves_character_positions():
    document = create_document("doc001")

    result = BatchChunker().chunk_documents([document])

    first_chunk = result.chunks[0]

    assert first_chunk.start_char == 0
    assert first_chunk.end_char == 500


def test_failed_document_does_not_stop_remaining_documents():
    documents = [
        create_document("doc001"),
        create_document("doc_fail"),
        create_document("doc003"),
    ]

    result = BatchChunker(
        chunker=FailingChunker(),
    ).chunk_documents(documents)

    assert result.documents_processed == 3
    assert result.documents_succeeded == 2
    assert result.documents_failed == 1
    assert result.chunks_created == 2


def test_failed_document_records_error_details():
    document = create_document("doc_fail")

    result = BatchChunker(
        chunker=FailingChunker(),
    ).chunk_documents([document])

    failed_result = result.documents[0]

    assert failed_result.status is ChunkingStatus.FAILED
    assert failed_result.error_type == "RuntimeError"
    assert failed_result.error_message == "Simulated chunking failure."


def test_document_producing_no_chunks_is_skipped():
    document = create_document("doc001")

    result = BatchChunker(
        chunker=EmptyChunker(),
    ).chunk_documents([document])

    document_result = result.documents[0]

    assert document_result.status is ChunkingStatus.SKIPPED
    assert document_result.reason == "The document produced no chunks."
    assert result.documents_skipped == 1
    assert result.chunks_created == 0


def test_invalid_chunker_output_is_recorded_as_failure():
    document = create_document("doc001")

    result = BatchChunker(
        chunker=InvalidOutputChunker(),
    ).chunk_documents([document])

    assert result.documents_failed == 1
    assert result.documents[0].error_type == "TypeError"


def test_invalid_chunker_container_is_recorded_as_failure():
    document = create_document("doc001")

    result = BatchChunker(
        chunker=InvalidContainerChunker(),
    ).chunk_documents([document])

    assert result.documents_failed == 1
    assert result.documents[0].error_type == "TypeError"


def test_empty_batch_returns_successful_empty_result():
    result = BatchChunker().chunk_documents([])

    assert result.documents_processed == 0
    assert result.chunks_created == 0
    assert result.chunks == ()
    assert result.is_successful is True


def test_non_document_input_is_rejected_before_processing():
    documents = [
        create_document("doc001"),
        "invalid document",
    ]

    with pytest.raises(TypeError, match="Document instance"):
        BatchChunker().chunk_documents(documents)


def test_non_list_or_tuple_input_is_rejected():
    with pytest.raises(TypeError, match="list or tuple"):
        BatchChunker().chunk_documents("not a document collection")


def test_batch_result_reports_failures():
    documents = [
        create_document("doc001"),
        create_document("doc_fail"),
    ]

    result = BatchChunker(
        chunker=FailingChunker(),
    ).chunk_documents(documents)

    assert result.has_failures is True
    assert result.is_successful is False


def test_batch_result_is_successful_when_documents_are_skipped():
    result = BatchChunker(
        chunker=EmptyChunker(),
    ).chunk_documents([create_document("doc001")])

    assert result.documents_skipped == 1
    assert result.has_failures is False
    assert result.is_successful is True
