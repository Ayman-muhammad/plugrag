
import pytest

from plugrag.application.chunking import CharacterChunker
from plugrag.domain.models import Document


def create_document(content: str) -> Document:
    return Document(

        document_id="doc001",
        content=content,
        source="sample.txt",
        metadata={"author": "PlugRAG"},
        
    )


def test_document_is_split_into_expected_number_of_chunks():
    document = create_document("A" * 1200)

    chunker = CharacterChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_document(document)

    assert len(chunks) == 3


def test_chunk_sizes_respect_configured_limit():
    document = create_document("A" * 1200)

    chunker = CharacterChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_document(document)

    assert all(len(chunk.content) <= 500 for chunk in chunks)


def test_chunks_have_expected_overlap():
    document = create_document("A" * 1200)

    chunker = CharacterChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_document(document)

    assert chunks[0].content[-100:] == chunks[1].content[:100]


def test_final_chunk_contains_remaining_content():
    document = create_document("A" * 1200)

    chunker = CharacterChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_document(document)

    assert len(chunks[-1].content) == 400


def test_chunk_positions_are_correct():
    document = create_document("A" * 1200)

    chunker = CharacterChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_document(document)

    assert chunks[0].start_char == 0
    assert chunks[0].end_char == 500

    assert chunks[1].start_char == 400
    assert chunks[1].end_char == 900

    assert chunks[2].start_char == 800
    assert chunks[2].end_char == 1200


def test_chunk_ids_are_unique():
    document = create_document("A" * 1200)

    chunker = CharacterChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_document(document)

    chunk_ids = [chunk.chunk_id for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_document_metadata_is_preserved():
    document = create_document("A" * 600)

    chunker = CharacterChunker(
        chunk_size=500,
        chunk_overlap=100,
    )

    chunks = chunker.chunk_document(document)

    assert chunks[0].metadata["author"] == "PlugRAG"


def test_invalid_chunk_size_raises_error():
    with pytest.raises(ValueError):
        CharacterChunker(chunk_size=0)


def test_overlap_cannot_equal_chunk_size():
    with pytest.raises(ValueError):
        CharacterChunker(
            chunk_size=500,
            chunk_overlap=500,
        )


def test_negative_overlap_raises_error():
    with pytest.raises(ValueError):
        CharacterChunker(
            chunk_size=500,
            chunk_overlap=-1,
        )


def test_empty_document_returns_no_chunks():
    document = Document.__new__(Document)
    document.document_id = "doc001"
    document.content = ""
    document.source = "sample.txt"
    document.metadata = {}

    chunker = CharacterChunker()

    assert chunker.chunk_document(document) == []


def test_no_redundant_chunk_is_created_after_document_ends():
    document = create_document("A" * 581)

    chunker = CharacterChunker(
        chunk_size=180,
        chunk_overlap=40,
    )

    chunks = chunker.chunk_document(document)

    assert len(chunks) == 4
    assert chunks[-1].start_char == 420
    assert chunks[-1].end_char == 581


def test_final_chunk_reaches_exact_document_end():
    document = create_document("A" * 581)

    chunker = CharacterChunker(
        chunk_size=180,
        chunk_overlap=40,
    )

    chunks = chunker.chunk_document(document)

    assert chunks[-1].end_char == len(document.content)


def test_exact_chunk_boundary_does_not_create_extra_chunk():
    document = create_document("A" * 460)

    chunker = CharacterChunker(
        chunk_size=180,
        chunk_overlap=40,
    )

    chunks = chunker.chunk_document(document)

    assert len(chunks) == 3
    assert chunks[-1].start_char == 280
    assert chunks[-1].end_char == 460
    assert len(chunks[-1].content) == 180