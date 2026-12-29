"""Tests for the in-memory vector storage adapter."""

import pytest

from plugrag.domain.models import Chunk, EmbeddedChunk
from plugrag.infrastructure.vectorstores import InMemoryVectorStore


def make_embedded_chunk(
    chunk_id: str,
    vector: tuple[float, ...] = (1.0, 0.0, 0.0),
    model_name: str = "test-model",
    content: str = "Sample content.",
    document_id: str | None = None,
    source_path: str | None = None,
) -> EmbeddedChunk:
    """Create a valid embedded chunk for testing."""

    metadata = {"category": "test"}

    if source_path is not None:
        metadata["ingestion"] = {"source_path": source_path}

    chunk = Chunk(
        chunk_id=chunk_id,
        document_id=(
            document_id
            if document_id is not None
            else f"document-{chunk_id}"
        ),
        source="sample.txt",
        content=content,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
        metadata=metadata,
    )

    return EmbeddedChunk(
        chunk=chunk,
        vector=vector,
        model_name=model_name,
    )


def test_upsert_stores_embedded_chunk() -> None:
    store = InMemoryVectorStore()
    embedded_chunk = make_embedded_chunk("chunk-1")

    store.upsert(embedded_chunk)

    assert store.count == 1
    assert store.get("chunk-1") == embedded_chunk


def test_upsert_many_stores_multiple_chunks() -> None:
    store = InMemoryVectorStore()

    chunks = (
        make_embedded_chunk("chunk-1"),
        make_embedded_chunk("chunk-2", (0.0, 1.0, 0.0)),
    )

    store.upsert_many(chunks)

    assert store.count == 2
    assert store.get("chunk-1") is not None
    assert store.get("chunk-2") is not None


def test_upsert_replaces_existing_chunk() -> None:
    store = InMemoryVectorStore()

    original = make_embedded_chunk(
        "chunk-1",
        content="Original content.",
    )

    updated = make_embedded_chunk(
        "chunk-1",
        vector=(0.0, 1.0, 0.0),
        content="Updated content.",
    )

    store.upsert(original)
    store.upsert(updated)

    assert store.count == 1
    assert store.get("chunk-1").content == "Updated content."


def test_get_returns_none_for_unknown_chunk() -> None:
    store = InMemoryVectorStore()

    assert store.get("unknown") is None


def test_delete_removes_existing_chunk() -> None:
    store = InMemoryVectorStore()
    store.upsert(make_embedded_chunk("chunk-1"))

    assert store.delete("chunk-1") is True
    assert store.count == 0
    assert store.get("chunk-1") is None


def test_delete_returns_false_for_unknown_chunk() -> None:
    store = InMemoryVectorStore()

    assert store.delete("unknown") is False


def test_delete_by_document_id_removes_all_document_chunks() -> None:
    store = InMemoryVectorStore()

    store.upsert_many(
        (
            make_embedded_chunk(
                "document-a-chunk-1",
                document_id="document-a",
            ),
            make_embedded_chunk(
                "document-a-chunk-2",
                vector=(0.0, 1.0, 0.0),
                document_id="document-a",
            ),
            make_embedded_chunk(
                "document-b-chunk-1",
                vector=(0.0, 0.0, 1.0),
                document_id="document-b",
            ),
        )
    )

    store.delete_by_document_id("document-a")

    assert store.count == 1
    assert store.get("document-a-chunk-1") is None
    assert store.get("document-a-chunk-2") is None
    assert store.get("document-b-chunk-1") is not None


def test_delete_by_document_id_is_no_op_for_unknown_document() -> None:
    store = InMemoryVectorStore()
    store.upsert(make_embedded_chunk("chunk-1"))

    store.delete_by_document_id("unknown-document")

    assert store.count == 1
    assert store.get("chunk-1") is not None


@pytest.mark.parametrize(
    ("document_id", "exception"),
    [
        (None, TypeError),
        ("", ValueError),
        ("   ", ValueError),
    ],
)
def test_delete_by_document_id_rejects_invalid_identifier(
    document_id,
    exception,
) -> None:
    store = InMemoryVectorStore()

    with pytest.raises(exception):
        store.delete_by_document_id(document_id)


def test_delete_by_document_id_preserves_embedding_configuration() -> None:
    store = InMemoryVectorStore()

    store.upsert(make_embedded_chunk("chunk-1"))
    store.delete_by_document_id("document-chunk-1")

    # Deleting records must not behave like clear(): the store retains
    # the embedding model and vector dimension configuration.
    with pytest.raises(ValueError, match="model"):
        store.upsert(
            make_embedded_chunk(
                "chunk-2",
                model_name="different-model",
            )
        )

    assert store.count == 0


def test_delete_by_source_path_removes_all_source_chunks() -> None:
    store = InMemoryVectorStore()

    store.upsert_many(
        (
            make_embedded_chunk(
                "source-a-chunk-1",
                source_path="/documents/source-a.pdf",
            ),
            make_embedded_chunk(
                "source-a-chunk-2",
                vector=(0.0, 1.0, 0.0),
                source_path="/documents/source-a.pdf",
            ),
            make_embedded_chunk(
                "source-b-chunk-1",
                vector=(0.0, 0.0, 1.0),
                source_path="/documents/source-b.pdf",
            ),
        )
    )

    store.delete_by_source_path("/documents/source-a.pdf")

    assert store.count == 1
    assert store.get("source-a-chunk-1") is None
    assert store.get("source-a-chunk-2") is None
    assert store.get("source-b-chunk-1") is not None


def test_delete_by_source_path_removes_chunks_across_documents() -> None:
    store = InMemoryVectorStore()

    store.upsert_many(
        (
            make_embedded_chunk(
                "pdf-page-1-chunk",
                document_id="pdf-page-1",
                source_path="/documents/report.pdf",
            ),
            make_embedded_chunk(
                "pdf-page-2-chunk",
                vector=(0.0, 1.0, 0.0),
                document_id="pdf-page-2",
                source_path="/documents/report.pdf",
            ),
            make_embedded_chunk(
                "other-document-chunk",
                vector=(0.0, 0.0, 1.0),
                document_id="other-document",
                source_path="/documents/other.pdf",
            ),
        )
    )

    store.delete_by_source_path("/documents/report.pdf")

    assert store.count == 1
    assert store.get("pdf-page-1-chunk") is None
    assert store.get("pdf-page-2-chunk") is None
    assert store.get("other-document-chunk") is not None


def test_delete_by_source_path_is_no_op_for_unknown_source() -> None:
    store = InMemoryVectorStore()

    store.upsert(
        make_embedded_chunk(
            "chunk-1",
            source_path="/documents/existing.pdf",
        )
    )

    store.delete_by_source_path("/documents/unknown.pdf")

    assert store.count == 1
    assert store.get("chunk-1") is not None


@pytest.mark.parametrize(
    ("source_path", "exception"),
    [
        (None, TypeError),
        (123, TypeError),
        ("", ValueError),
        ("   ", ValueError),
    ],
)
def test_delete_by_source_path_rejects_invalid_path(
    source_path,
    exception,
) -> None:
    store = InMemoryVectorStore()

    with pytest.raises(exception):
        store.delete_by_source_path(source_path)


def test_delete_by_source_path_preserves_embedding_configuration() -> None:
    store = InMemoryVectorStore()

    store.upsert(
        make_embedded_chunk(
            "chunk-1",
            source_path="/documents/report.pdf",
        )
    )

    store.delete_by_source_path("/documents/report.pdf")

    # Source deletion must preserve the store's embedding configuration.
    with pytest.raises(ValueError, match="model"):
        store.upsert(
            make_embedded_chunk(
                "chunk-2",
                model_name="different-model",
                source_path="/documents/other.pdf",
            )
        )

    assert store.count == 0


def test_clear_removes_all_records() -> None:
    store = InMemoryVectorStore()

    store.upsert_many(
        (
            make_embedded_chunk("chunk-1"),
            make_embedded_chunk("chunk-2"),
        )
    )

    store.clear()

    assert store.count == 0


def test_clear_resets_model_and_dimension_configuration() -> None:
    store = InMemoryVectorStore()

    store.upsert(make_embedded_chunk("chunk-1"))

    store.clear()

    different_model_chunk = make_embedded_chunk(
        "chunk-2",
        vector=(1.0, 0.0),
        model_name="different-model",
    )

    store.upsert(different_model_chunk)

    assert store.count == 1
    assert store.get("chunk-2").model_name == "different-model"


def test_empty_batch_is_a_no_op() -> None:
    store = InMemoryVectorStore()

    store.upsert_many(())

    assert store.count == 0


def test_duplicate_ids_in_batch_are_rejected() -> None:
    store = InMemoryVectorStore()

    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        store.upsert_many(
            (
                make_embedded_chunk("chunk-1"),
                make_embedded_chunk("chunk-1", (0.0, 1.0, 0.0)),
            )
        )

    assert store.count == 0


def test_batch_with_different_models_is_rejected() -> None:
    store = InMemoryVectorStore()

    with pytest.raises(ValueError, match="same embedding model"):
        store.upsert_many(
            (
                make_embedded_chunk("chunk-1"),
                make_embedded_chunk("chunk-2", model_name="other-model"),
            )
        )

    assert store.count == 0


def test_batch_with_different_dimensions_is_rejected() -> None:
    store = InMemoryVectorStore()

    with pytest.raises(ValueError, match="same vector dimensions"):
        store.upsert_many(
            (
                make_embedded_chunk("chunk-1"),
                make_embedded_chunk("chunk-2", vector=(1.0, 0.0)),
            )
        )

    assert store.count == 0


def test_incompatible_model_cannot_be_added_to_existing_store() -> None:
    store = InMemoryVectorStore()
    store.upsert(make_embedded_chunk("chunk-1"))

    with pytest.raises(ValueError, match="model"):
        store.upsert(
            make_embedded_chunk("chunk-2", model_name="other-model")
        )

    assert store.count == 1


def test_incompatible_dimensions_cannot_be_added_to_existing_store() -> None:
    store = InMemoryVectorStore()
    store.upsert(make_embedded_chunk("chunk-1"))

    with pytest.raises(ValueError, match="dimensions"):
        store.upsert(
            make_embedded_chunk("chunk-2", vector=(1.0, 0.0))
        )

    assert store.count == 1


def test_invalid_batch_does_not_partially_modify_existing_store() -> None:
    store = InMemoryVectorStore()
    store.upsert(make_embedded_chunk("existing"))

    with pytest.raises(ValueError, match="same embedding model"):
        store.upsert_many(
            (
                make_embedded_chunk("new-1"),
                make_embedded_chunk("new-2", model_name="other-model"),
            )
        )

    assert store.count == 1
    assert store.get("existing") is not None
    assert store.get("new-1") is None


def test_zero_vectors_are_rejected() -> None:
    store = InMemoryVectorStore()

    with pytest.raises(ValueError, match="Zero vectors"):
        store.upsert(
            make_embedded_chunk("chunk-1", vector=(0.0, 0.0, 0.0))
        )

    assert store.count == 0


def test_search_returns_most_similar_chunks_first() -> None:
    store = InMemoryVectorStore()

    store.upsert_many(
        (
            make_embedded_chunk("orthogonal", (0.0, 1.0, 0.0)),
            make_embedded_chunk("similar", (0.9, 0.1, 0.0)),
            make_embedded_chunk("identical", (1.0, 0.0, 0.0)),
        )
    )

    results = store.search((1.0, 0.0, 0.0), limit=3)

    assert [result.chunk_id for result in results] == [
        "identical",
        "similar",
        "orthogonal",
    ]

    assert results[0].score == pytest.approx(1.0)


def test_search_respects_limit() -> None:
    store = InMemoryVectorStore()

    store.upsert_many(
        (
            make_embedded_chunk("chunk-1"),
            make_embedded_chunk("chunk-2", (0.0, 1.0, 0.0)),
            make_embedded_chunk("chunk-3", (0.0, 0.0, 1.0)),
        )
    )

    results = store.search((1.0, 0.0, 0.0), limit=2)

    assert len(results) == 2


def test_search_uses_chunk_id_for_deterministic_ties() -> None:
    store = InMemoryVectorStore()

    store.upsert_many(
        (
            make_embedded_chunk("chunk-b"),
            make_embedded_chunk("chunk-a"),
        )
    )

    results = store.search((1.0, 0.0, 0.0))

    assert [result.chunk_id for result in results] == [
        "chunk-a",
        "chunk-b",
    ]


def test_search_on_empty_store_returns_empty_tuple() -> None:
    store = InMemoryVectorStore()

    assert store.search((1.0, 0.0, 0.0)) == ()


def test_search_rejects_dimension_mismatch() -> None:
    store = InMemoryVectorStore()
    store.upsert(make_embedded_chunk("chunk-1"))

    with pytest.raises(ValueError, match="dimensions"):
        store.search((1.0, 0.0))


def test_search_rejects_zero_query_vector() -> None:
    store = InMemoryVectorStore()
    store.upsert(make_embedded_chunk("chunk-1"))

    with pytest.raises(ValueError, match="Zero vectors"):
        store.search((0.0, 0.0, 0.0))


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_search_rejects_invalid_limits(limit) -> None:
    store = InMemoryVectorStore()

    with pytest.raises(ValueError, match="limit"):
        store.search((1.0, 0.0, 0.0), limit=limit)


def test_get_returns_defensive_copy() -> None:
    store = InMemoryVectorStore()
    store.upsert(make_embedded_chunk("chunk-1"))

    retrieved = store.get("chunk-1")
    retrieved.chunk.metadata["category"] = "modified"

    stored = store.get("chunk-1")

    assert stored.chunk.metadata["category"] == "test"


def test_search_returns_defensive_copies() -> None:
    store = InMemoryVectorStore()
    store.upsert(make_embedded_chunk("chunk-1"))

    result = store.search((1.0, 0.0, 0.0))[0]
    result.embedded_chunk.chunk.metadata["category"] = "modified"

    stored = store.get("chunk-1")

    assert stored.chunk.metadata["category"] == "test"


def test_store_rejects_invalid_chunk_identifier() -> None:
    store = InMemoryVectorStore()

    with pytest.raises(ValueError, match="Chunk ID"):
        store.get("   ")
