
"""Tests for the vector store application service."""

import pytest

from plugrag.application.retrieval import VectorStoreService
from plugrag.domain.models import Chunk, EmbeddedChunk
from plugrag.infrastructure.vectorstores import InMemoryVectorStore


class FakeEmbedder:
    """Return deterministic vectors for natural-language queries."""

    def __init__(self, vector=None):
        self.vector = vector or [1.0, 0.0, 0.0]
        self.received_texts = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.received_texts = texts
        return [self.vector for _ in texts]


def make_embedded_chunk(
    chunk_id: str,
    vector: tuple[float, ...] = (1.0, 0.0, 0.0),
    model_name: str = "test-model",
) -> EmbeddedChunk:
    """Create a valid embedded chunk."""

    content = f"Content for {chunk_id}."

    chunk = Chunk(
        chunk_id=chunk_id,
        document_id=f"document-{chunk_id}",
        source="sample.txt",
        content=content,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
    )

    return EmbeddedChunk(
        chunk=chunk,
        vector=vector,
        model_name=model_name,
    )


def make_service(embedder=None, store=None):
    """Construct the application service with test dependencies."""

    return VectorStoreService(
        vector_store=store or InMemoryVectorStore(),
        embedder=embedder or FakeEmbedder(),
        model_name="test-model",
    )


def test_index_chunks_returns_number_of_indexed_chunks() -> None:
    store = InMemoryVectorStore()
    service = make_service(store=store)

    chunks = (
        make_embedded_chunk("chunk-1"),
        make_embedded_chunk("chunk-2", (0.0, 1.0, 0.0)),
    )

    indexed_count = service.index_chunks(chunks)

    assert indexed_count == 2
    assert store.count == 2


def test_index_empty_collection_returns_zero() -> None:
    store = InMemoryVectorStore()
    service = make_service(store=store)

    assert service.index_chunks(()) == 0
    assert store.count == 0


def test_index_rejects_wrong_model_identity() -> None:
    store = InMemoryVectorStore()
    service = make_service(store=store)

    with pytest.raises(ValueError, match="expected"):
        service.index_chunks(
            (
                make_embedded_chunk(
                    "chunk-1",
                    model_name="different-model",
                ),
            )
        )

    assert store.count == 0


def test_index_rejects_duplicate_chunk_ids() -> None:
    service = make_service()

    with pytest.raises(ValueError, match="Duplicate"):
        service.index_chunks(
            (
                make_embedded_chunk("chunk-1"),
                make_embedded_chunk("chunk-1"),
            )
        )


def test_index_rejects_invalid_objects() -> None:
    service = make_service()

    with pytest.raises(TypeError, match="EmbeddedChunk"):
        service.index_chunks(("invalid",))


def test_search_embeds_query_and_returns_ranked_results() -> None:
    store = InMemoryVectorStore()
    embedder = FakeEmbedder()
    service = make_service(embedder=embedder, store=store)

    service.index_chunks(
        (
            make_embedded_chunk("orthogonal", (0.0, 1.0, 0.0)),
            make_embedded_chunk("matching", (1.0, 0.0, 0.0)),
        )
    )

    results = service.search("  Explain vector retrieval  ", limit=2)

    assert embedder.received_texts == ["Explain vector retrieval"]
    assert [result.chunk_id for result in results] == [
        "matching",
        "orthogonal",
    ]


def test_search_returns_original_chunk_content_and_provenance() -> None:
    store = InMemoryVectorStore()
    service = make_service(store=store)

    original = make_embedded_chunk("chunk-1")
    service.index_chunks((original,))

    results = service.search("sample query")

    assert results[0].content == original.content
    assert results[0].source == original.source
    assert results[0].embedded_chunk.chunk.document_id == original.document_id


def test_search_rejects_blank_query() -> None:
    service = make_service()

    with pytest.raises(ValueError, match="query"):
        service.search("   ")


def test_search_rejects_invalid_limit() -> None:
    service = make_service()

    with pytest.raises(ValueError, match="limit"):
        service.search("sample query", limit=0)


def test_search_rejects_multiple_query_vectors() -> None:
    class InvalidEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            return [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]

    service = make_service(embedder=InvalidEmbedder())

    with pytest.raises(ValueError, match="exactly one"):
        service.search("sample query")


def test_search_rejects_non_finite_query_vector() -> None:
    service = make_service(
        embedder=FakeEmbedder([float("nan"), 0.0, 0.0])
    )

    with pytest.raises(ValueError, match="finite"):
        service.search("sample query")


def test_search_rejects_zero_query_vector() -> None:
    service = make_service(
        embedder=FakeEmbedder([0.0, 0.0, 0.0])
    )

    with pytest.raises(ValueError, match="Zero vectors"):
        service.search("sample query")


def test_search_returns_empty_results_for_empty_store() -> None:
    service = make_service()

    results = service.search("sample query")

    assert results == ()
