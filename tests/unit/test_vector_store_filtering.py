"""Cross-adapter tests for metadata-aware vector retrieval."""

import pytest
from qdrant_client import QdrantClient

from plugrag.application.retrieval import VectorStoreService
from plugrag.domain.models import (
    Chunk,
    EmbeddedChunk,
    VectorSearchFilter,
)
from plugrag.infrastructure.vectorstores import (
    InMemoryVectorStore,
    QdrantVectorStore,
)

MODEL_NAME = "test-model"
VECTOR_SIZE = 3
QUERY_VECTOR = (1.0, 0.0, 0.0)


def make_embedded_chunk(
    chunk_id: str,
    *,
    vector: tuple[float, ...] = QUERY_VECTOR,
    document_id: str | None = None,
    source: str = "sample.txt",
    metadata: dict | None = None,
) -> EmbeddedChunk:
    """Build a chunk with configurable provenance and metadata."""

    content = f"Content for {chunk_id}."

    chunk = Chunk(
        chunk_id=chunk_id,
        document_id=document_id or f"document-{chunk_id}",
        source=source,
        content=content,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
        metadata=(
            metadata
            if metadata is not None
            else {"category": "general", "verified": False}
        ),
    )

    return EmbeddedChunk(
        chunk=chunk,
        vector=vector,
        model_name=MODEL_NAME,
    )


@pytest.fixture(params=["in_memory", "qdrant"])
def vector_store(request):
    """
    Supply the same test scenarios with both adapter implementations.

    Each Qdrant test receives an isolated in-memory collection.
    """

    if request.param == "in_memory":
        yield InMemoryVectorStore()
        return

    client = QdrantClient(":memory:")

    store = QdrantVectorStore(
        vector_size=VECTOR_SIZE,
        model_name=MODEL_NAME,
        collection_name="filtering_test_chunks",
        client=client,
    )

    try:
        yield store
    finally:
        client.close()


def populate_store(vector_store) -> None:
    """Insert records with deliberately different filter attributes."""

    vector_store.upsert_many(
        (
            make_embedded_chunk(
                "finance-verified",
                document_id="finance-report",
                source="finance.pdf",
                metadata={
                    "category": "finance",
                    "verified": True,
                    "department": "accounts",
                },
            ),
            make_embedded_chunk(
                "finance-unverified",
                vector=(0.9, 0.1, 0.0),
                document_id="finance-report",
                source="finance.pdf",
                metadata={
                    "category": "finance",
                    "verified": False,
                    "department": "accounts",
                },
            ),
            make_embedded_chunk(
                "engineering-verified",
                vector=(0.8, 0.2, 0.0),
                document_id="engineering-report",
                source="engineering.pdf",
                metadata={
                    "category": "engineering",
                    "verified": True,
                    "department": "technology",
                },
            ),
            make_embedded_chunk(
                "other-finance",
                vector=(0.7, 0.3, 0.0),
                document_id="other-finance-report",
                source="archive.pdf",
                metadata={
                    "category": "finance",
                    "verified": True,
                    "department": "accounts",
                },
            ),
        )
    )


def test_source_filter_returns_only_matching_chunks(vector_store) -> None:
    populate_store(vector_store)

    results = vector_store.search(
        QUERY_VECTOR,
        filters=VectorSearchFilter(source="finance.pdf"),
    )

    assert {result.chunk_id for result in results} == {
        "finance-verified",
        "finance-unverified",
    }


def test_document_id_filter_returns_only_matching_chunks(vector_store) -> None:
    populate_store(vector_store)

    results = vector_store.search(
        QUERY_VECTOR,
        filters=VectorSearchFilter(document_id="finance-report"),
    )

    assert {result.chunk_id for result in results} == {
        "finance-verified",
        "finance-unverified",
    }


def test_metadata_filter_returns_only_matching_chunks(vector_store) -> None:
    populate_store(vector_store)

    results = vector_store.search(
        QUERY_VECTOR,
        filters=VectorSearchFilter(
            metadata={"category": "finance"}
        ),
    )

    assert {result.chunk_id for result in results} == {
        "finance-verified",
        "finance-unverified",
        "other-finance",
    }


def test_combined_filters_use_and_semantics(vector_store) -> None:
    populate_store(vector_store)

    results = vector_store.search(
        QUERY_VECTOR,
        filters=VectorSearchFilter(
            source="finance.pdf",
            document_id="finance-report",
            metadata={
                "category": "finance",
                "verified": True,
            },
        ),
    )

    assert [result.chunk_id for result in results] == [
        "finance-verified"
    ]


def test_filter_with_no_matches_returns_empty_tuple(vector_store) -> None:
    populate_store(vector_store)

    results = vector_store.search(
        QUERY_VECTOR,
        filters=VectorSearchFilter(
            source="missing.pdf"
        ),
    )

    assert results == ()


def test_filter_is_applied_before_top_k_limit(vector_store) -> None:
    populate_store(vector_store)

    results = vector_store.search(
        QUERY_VECTOR,
        limit=1,
        filters=VectorSearchFilter(
            metadata={"category": "finance"}
        ),
    )

    assert len(results) == 1
    assert results[0].chunk_id == "finance-verified"


def test_missing_metadata_key_does_not_match(vector_store) -> None:
    populate_store(vector_store)

    results = vector_store.search(
        QUERY_VECTOR,
        filters=VectorSearchFilter(
            metadata={"missing_key": "anything"}
        ),
    )

    assert results == ()


def test_empty_filter_preserves_unfiltered_search(vector_store) -> None:
    populate_store(vector_store)

    unfiltered = vector_store.search(QUERY_VECTOR)
    filtered = vector_store.search(
        QUERY_VECTOR,
        filters=VectorSearchFilter(),
    )

    assert [result.chunk_id for result in filtered] == [
        result.chunk_id for result in unfiltered
    ]


def test_invalid_filter_type_is_rejected_by_adapter(vector_store) -> None:
    populate_store(vector_store)

    with pytest.raises(TypeError, match="VectorSearchFilter"):
        vector_store.search(
            QUERY_VECTOR,
            filters="finance.pdf",
        )


class FakeEmbedder:
    """Provide a deterministic query embedding for service tests."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(QUERY_VECTOR) for _ in texts]


def test_application_service_exposes_filtering() -> None:
    store = InMemoryVectorStore()

    populate_store(store)

    service = VectorStoreService(
        vector_store=store,
        embedder=FakeEmbedder(),
        model_name=MODEL_NAME,
    )

    results = service.search(
        "Find verified finance material",
        filters=VectorSearchFilter(
            source="finance.pdf",
            metadata={
                "category": "finance",
                "verified": True,
            },
        ),
    )

    assert [result.chunk_id for result in results] == [
        "finance-verified"
    ]


def test_application_service_rejects_invalid_filter_type() -> None:
    service = VectorStoreService(
        vector_store=InMemoryVectorStore(),
        embedder=FakeEmbedder(),
        model_name=MODEL_NAME,
    )

    with pytest.raises(TypeError, match="VectorSearchFilter"):
        service.search(
            "Find finance material",
            filters="finance.pdf",
        )