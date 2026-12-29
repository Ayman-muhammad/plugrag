"""Tests for the Qdrant vector storage adapter."""

import pytest
from qdrant_client import QdrantClient

import plugrag.infrastructure.vectorstores.qdrant as qdrant_module
from plugrag.domain.models import Chunk, EmbeddedChunk
from plugrag.infrastructure.vectorstores.qdrant import QdrantVectorStore

MODEL_NAME = "test-model"
VECTOR_SIZE = 3


@pytest.fixture
def store():
    """Create an isolated in-memory Qdrant collection for each test."""

    client = QdrantClient(":memory:")

    vector_store = QdrantVectorStore(
        vector_size=VECTOR_SIZE,
        model_name=MODEL_NAME,
        collection_name="test_chunks",
        client=client,
    )

    yield vector_store

    # The injected client belongs to this fixture, not the adapter.
    client.close()


def make_embedded_chunk(
    chunk_id: str,
    vector: tuple[float, ...] = (1.0, 0.0, 0.0),
    model_name: str = MODEL_NAME,
    content: str = "Sample content.",
    document_id: str | None = None,
    source_path: str | None = None,
) -> EmbeddedChunk:
    """Create a valid embedded chunk with complete provenance."""

    metadata = {
        "category": "test",
        "attributes": {"verified": True},
    }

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


def test_constructor_creates_collection(store) -> None:
    assert store.count == 0


def test_upsert_stores_embedded_chunk(store) -> None:
    embedded_chunk = make_embedded_chunk("chunk-1")

    store.upsert(embedded_chunk)

    assert store.count == 1
    assert store.get("chunk-1") == embedded_chunk


def test_upsert_many_stores_multiple_chunks(store) -> None:
    chunks = (
        make_embedded_chunk("chunk-1"),
        make_embedded_chunk("chunk-2", (0.0, 1.0, 0.0)),
    )

    store.upsert_many(chunks)

    assert store.count == 2
    assert store.get("chunk-1") is not None
    assert store.get("chunk-2") is not None


def test_upsert_replaces_existing_chunk(store) -> None:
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
    assert store.get("chunk-1") == updated


def test_get_returns_none_for_unknown_chunk(store) -> None:
    assert store.get("unknown") is None


def test_get_preserves_complete_chunk_provenance(store) -> None:
    """Verify retrieval preserves chunk data without deleting the stored chunk."""

    original = make_embedded_chunk("chunk-1")

    store.upsert(original)
    retrieved = store.get("chunk-1")

    assert retrieved is not None
    assert retrieved.chunk.chunk_id == original.chunk.chunk_id
    assert retrieved.chunk.document_id == original.chunk.document_id
    assert retrieved.chunk.source == original.chunk.source
    assert retrieved.chunk.content == original.chunk.content
    assert retrieved.chunk.chunk_index == original.chunk.chunk_index
    assert retrieved.chunk.start_char == original.chunk.start_char
    assert retrieved.chunk.end_char == original.chunk.end_char
    assert retrieved.chunk.metadata == original.chunk.metadata
    assert retrieved.vector == original.vector
    assert retrieved.model_name == original.model_name

    # Retrieval must be non-destructive.
    assert store.get("chunk-1") == original
    assert store.count == 1


def test_get_returns_independent_metadata(store) -> None:
    store.upsert(make_embedded_chunk("chunk-1"))

    retrieved = store.get("chunk-1")
    retrieved.chunk.metadata["category"] = "modified"
    retrieved.chunk.metadata["attributes"]["verified"] = False

    stored = store.get("chunk-1")

    assert stored.chunk.metadata["category"] == "test"
    assert stored.chunk.metadata["attributes"]["verified"] is True


def test_empty_batch_is_a_no_op(store) -> None:
    store.upsert_many(())

    assert store.count == 0


def test_duplicate_ids_in_batch_are_rejected(store) -> None:
    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        store.upsert_many(
            (
                make_embedded_chunk("chunk-1"),
                make_embedded_chunk("chunk-1", (0.0, 1.0, 0.0)),
            )
        )

    assert store.count == 0


def test_invalid_batch_does_not_partially_modify_store(store) -> None:
    store.upsert(make_embedded_chunk("existing"))

    with pytest.raises(ValueError, match="expected"):
        store.upsert_many(
            (
                make_embedded_chunk("new-1"),
                make_embedded_chunk(
                    "new-2",
                    model_name="different-model",
                ),
            )
        )

    assert store.count == 1
    assert store.get("existing") is not None
    assert store.get("new-1") is None


def test_upsert_rejects_wrong_vector_dimensions(store) -> None:
    with pytest.raises(ValueError, match="dimensions"):
        store.upsert(
            make_embedded_chunk("chunk-1", vector=(1.0, 0.0))
        )

    assert store.count == 0


def test_upsert_rejects_wrong_model(store) -> None:
    with pytest.raises(ValueError, match="model"):
        store.upsert(
            make_embedded_chunk(
                "chunk-1",
                model_name="different-model",
            )
        )

    assert store.count == 0


def test_upsert_rejects_zero_vector(store) -> None:
    with pytest.raises(ValueError, match="zero vector"):
        store.upsert(
            make_embedded_chunk("chunk-1", vector=(0.0, 0.0, 0.0))
        )

    assert store.count == 0


def test_upsert_rejects_non_json_metadata(store) -> None:
    chunk = Chunk(
        chunk_id="chunk-1",
        document_id="document-1",
        source="sample.txt",
        content="Sample content.",
        chunk_index=0,
        start_char=0,
        end_char=15,
        metadata={"unsupported": object()},
    )

    embedded_chunk = EmbeddedChunk(
        chunk=chunk,
        vector=(1.0, 0.0, 0.0),
        model_name=MODEL_NAME,
    )

    with pytest.raises(ValueError, match="JSON-compatible"):
        store.upsert(embedded_chunk)

    assert store.count == 0


def test_search_returns_most_similar_chunks_first(store) -> None:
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
    assert results[0].content == "Sample content."


def test_search_respects_limit(store) -> None:
    store.upsert_many(
        (
            make_embedded_chunk("chunk-1"),
            make_embedded_chunk("chunk-2", (0.0, 1.0, 0.0)),
            make_embedded_chunk("chunk-3", (0.0, 0.0, 1.0)),
        )
    )

    results = store.search((1.0, 0.0, 0.0), limit=2)

    assert len(results) == 2


def test_search_on_empty_store_returns_empty_tuple(store) -> None:
    assert store.search((1.0, 0.0, 0.0)) == ()


def test_search_rejects_dimension_mismatch(store) -> None:
    with pytest.raises(ValueError, match="dimensions"):
        store.search((1.0, 0.0))


def test_search_rejects_zero_query_vector(store) -> None:
    with pytest.raises(ValueError, match="zero vector"):
        store.search((0.0, 0.0, 0.0))


@pytest.mark.parametrize("limit", [0, -1])
def test_search_rejects_non_positive_limit(store, limit) -> None:
    with pytest.raises(ValueError, match="limit"):
        store.search((1.0, 0.0, 0.0), limit=limit)


@pytest.mark.parametrize("limit", [True, 1.5])
def test_search_rejects_non_integer_limit(store, limit) -> None:
    with pytest.raises(TypeError, match="limit"):
        store.search((1.0, 0.0, 0.0), limit=limit)


def test_delete_removes_existing_chunk(store) -> None:
    store.upsert(make_embedded_chunk("chunk-1"))

    assert store.delete("chunk-1") is True
    assert store.count == 0
    assert store.get("chunk-1") is None


def test_delete_returns_false_for_unknown_chunk(store) -> None:
    assert store.delete("unknown") is False


def test_delete_by_document_id_removes_all_document_chunks(store) -> None:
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


def test_delete_by_document_id_is_no_op_for_unknown_document(store) -> None:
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
    store,
    document_id,
    exception,
) -> None:
    with pytest.raises(exception):
        store.delete_by_document_id(document_id)


def test_delete_by_source_path_removes_all_source_chunks(store) -> None:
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


def test_delete_by_source_path_removes_chunks_across_documents(store) -> None:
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


def test_delete_by_source_path_is_no_op_for_unknown_source(store) -> None:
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
    store,
    source_path,
    exception,
) -> None:
    with pytest.raises(exception):
        store.delete_by_source_path(source_path)


def test_clear_removes_all_points_but_keeps_collection(store) -> None:
    store.upsert_many(
        (
            make_embedded_chunk("chunk-1"),
            make_embedded_chunk("chunk-2"),
        )
    )

    store.clear()

    assert store.count == 0

    # The collection remains configured for the original model and dimensions.
    store.upsert(make_embedded_chunk("chunk-3"))

    assert store.count == 1


def test_constructor_rejects_existing_dimension_mismatch() -> None:
    client = QdrantClient(":memory:")

    QdrantVectorStore(
        vector_size=3,
        model_name=MODEL_NAME,
        collection_name="shared_chunks",
        client=client,
    )

    with pytest.raises(ValueError, match="dimension mismatch"):
        QdrantVectorStore(
            vector_size=4,
            model_name=MODEL_NAME,
            collection_name="shared_chunks",
            client=client,
        )

    client.close()


def test_constructor_rejects_existing_model_mismatch() -> None:
    client = QdrantClient(":memory:")

    original_store = QdrantVectorStore(
        vector_size=3,
        model_name=MODEL_NAME,
        collection_name="shared_chunks",
        client=client,
    )

    original_store.upsert(make_embedded_chunk("chunk-1"))

    with pytest.raises(ValueError, match="Embedding model mismatch"):
        QdrantVectorStore(
            vector_size=3,
            model_name="different-model",
            collection_name="shared_chunks",
            client=client,
        )

    client.close()


def test_injected_client_is_not_closed_by_adapter() -> None:
    client = QdrantClient(":memory:")

    store = QdrantVectorStore(
        vector_size=3,
        model_name=MODEL_NAME,
        collection_name="ownership_test",
        client=client,
    )

    store.close()

    # The creator of an injected client retains ownership.
    assert client.collection_exists("ownership_test")

    client.close()


def test_owned_client_is_closed_when_collection_initialization_fails(
    monkeypatch,
    tmp_path,
) -> None:
    """An internally created client must be released after failed startup."""

    client = QdrantClient(":memory:")
    original_close = client.close
    close_calls = 0

    def tracked_close() -> None:
        nonlocal close_calls
        close_calls += 1
        original_close()

    def create_client(*, path: str) -> QdrantClient:
        """Return the test client in place of a persistent local client."""

        return client

    original_error = RuntimeError(
        "simulated collection initialization failure"
    )

    def fail_collection_initialization(self) -> None:
        raise original_error

    monkeypatch.setattr(client, "close", tracked_close)
    monkeypatch.setattr(qdrant_module, "QdrantClient", create_client)
    monkeypatch.setattr(
        QdrantVectorStore,
        "_ensure_collection",
        fail_collection_initialization,
    )

    with pytest.raises(RuntimeError) as exc_info:
        QdrantVectorStore(
            vector_size=VECTOR_SIZE,
            model_name=MODEL_NAME,
            path=tmp_path / "qdrant",
            collection_name="failed_initialization",
        )

    # The original failure must remain the exception observed by the caller.
    assert exc_info.value is original_error

    # The adapter owns this client and must close it exactly once.
    assert close_calls == 1


def test_injected_client_remains_open_when_collection_initialization_fails(
    monkeypatch,
) -> None:
    """A failed adapter construction must not close a caller-owned client."""

    client = QdrantClient(":memory:")
    original_error = RuntimeError(
        "simulated collection initialization failure"
    )

    def fail_collection_initialization(self) -> None:
        raise original_error

    monkeypatch.setattr(
        QdrantVectorStore,
        "_ensure_collection",
        fail_collection_initialization,
    )

    with pytest.raises(RuntimeError) as exc_info:
        QdrantVectorStore(
            vector_size=VECTOR_SIZE,
            model_name=MODEL_NAME,
            collection_name="injected_initialization_failure",
            client=client,
        )

    assert exc_info.value is original_error

    # The caller retains ownership, so the client must still be usable.
    assert client.get_collections().collections == []

    client.close()


def test_persistent_storage_survives_reopening(tmp_path) -> None:
    database_path = tmp_path / "qdrant"

    original = make_embedded_chunk(
        "persistent-chunk",
        content="This chunk must survive reopening.",
    )

    with QdrantVectorStore(
        vector_size=VECTOR_SIZE,
        model_name=MODEL_NAME,
        path=database_path,
        collection_name="persistent_chunks",
    ) as store:
        store.upsert(original)

        assert store.count == 1

    # The first client is closed before a new client opens the same database.
    with QdrantVectorStore(
        vector_size=VECTOR_SIZE,
        model_name=MODEL_NAME,
        path=database_path,
        collection_name="persistent_chunks",
    ) as reopened_store:
        retrieved = reopened_store.get("persistent-chunk")

        assert reopened_store.count == 1
        assert retrieved == original
