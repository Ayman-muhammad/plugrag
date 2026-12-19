
"""Cross-adapter tests for minimum similarity score retrieval."""

import math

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
    vector: tuple[float, ...],
    *,
    category: str = "general",
) -> EmbeddedChunk:
    """Build an embedded chunk with a predictable similarity score."""

    content = f"Content for {chunk_id}."

    chunk = Chunk(
        chunk_id=chunk_id,
        document_id=f"document-{chunk_id}",
        source="sample.txt",
        content=content,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
        metadata={"category": category},
    )

    return EmbeddedChunk(
        chunk=chunk,
        vector=vector,
        model_name=MODEL_NAME,
    )


@pytest.fixture(params=["in_memory", "qdrant"])
def vector_store(request):
    """Run identical threshold tests against both storage adapters."""

    if request.param == "in_memory":
        yield InMemoryVectorStore()
        return

    client = QdrantClient(":memory:")

    store = QdrantVectorStore(
        vector_size=VECTOR_SIZE,
        model_name=MODEL_NAME,
        collection_name="min_score_test_chunks",
        client=client,
    )

    try:
        yield store
    finally:
        client.close()


def populate_store(vector_store) -> None:
    """
    Insert records with known cosine similarities to QUERY_VECTOR.

    The vectors are unit vectors, so their first coordinate is
    their cosine similarity to the query vector.
    """

    vector_store.upsert_many(
        (
            make_embedded_chunk(
                "identical",
                (1.0, 0.0, 0.0),
                category="high",
            ),
            make_embedded_chunk(
                "high",
                (0.8, 0.6, 0.0),
                category="high",
            ),
            make_embedded_chunk(
                "orthogonal",
                (0.0, 1.0, 0.0),
                category="low",
            ),
            make_embedded_chunk(
                "opposite",
                (-1.0, 0.0, 0.0),
                category="low",
            ),
        )
    )


def test_min_score_excludes_results_below_threshold(vector_store) -> None:
    populate_store(vector_store)

    results = vector_store.search(
        QUERY_VECTOR,
        limit=10,
        min_score=0.5,
    )

    assert [result.chunk_id for result in results] == [
        "identical",
        "high",
    ]

    assert all(result.score >= 0.5 for result in results)


def test_min_score_is_inclusive(vector_store) -> None:
    populate_store(vector_store)

    # Obtain the actual score produced by this adapter.
    # This avoids assuming that floating-point cosine similarity
    # is represented as exactly 1.0 by every backend.
    unfiltered_results = vector_store.search(
        QUERY_VECTOR,
        limit=10,
    )

    identical_result = next(
        result
        for result in unfiltered_results
        if result.chunk_id == "identical"
    )

    # A result exactly at the threshold must be retained.
    results = vector_store.search(
        QUERY_VECTOR,
        limit=10,
        min_score=identical_result.score,
    )

    assert [result.chunk_id for result in results] == ["identical"]
    assert results[0].score == pytest.approx(identical_result.score)


def test_min_score_is_applied_before_top_k(vector_store) -> None:
    populate_store(vector_store)

    results = vector_store.search(
        QUERY_VECTOR,
        limit=2,
        min_score=0.5,
    )

    assert [result.chunk_id for result in results] == [
        "identical",
        "high",
    ]


def test_min_score_can_return_no_results(vector_store) -> None:
    populate_store(vector_store)

    results = vector_store.search(
        QUERY_VECTOR,
        limit=10,
        min_score=1.1,
    )

    assert results == ()


def test_min_score_none_preserves_unfiltered_search(vector_store) -> None:
    populate_store(vector_store)

    default_results = vector_store.search(QUERY_VECTOR)
    explicit_none_results = vector_store.search(
        QUERY_VECTOR,
        min_score=None,
    )

    assert [result.chunk_id for result in explicit_none_results] == [
        result.chunk_id for result in default_results
    ]


def test_min_score_works_with_metadata_filters(vector_store) -> None:
    populate_store(vector_store)

    results = vector_store.search(
        QUERY_VECTOR,
        limit=10,
        filters=VectorSearchFilter(
            metadata={"category": "high"},
        ),
        min_score=0.9,
    )

    assert [result.chunk_id for result in results] == ["identical"]


def test_min_score_minus_one_includes_all_cosine_results(vector_store) -> None:
    populate_store(vector_store)

    results = vector_store.search(
        QUERY_VECTOR,
        limit=10,
        min_score=-1.0,
    )

    assert [result.chunk_id for result in results] == [
        "identical",
        "high",
        "orthogonal",
        "opposite",
    ]

    assert all(result.score >= -1.0 for result in results)


@pytest.mark.parametrize(
    "min_score",
    [
        True,
        False,
        "0.5",
        object(),
    ],
)
def test_adapter_rejects_non_numeric_min_score(
    vector_store,
    min_score,
) -> None:
    populate_store(vector_store)

    with pytest.raises(TypeError, match="Minimum score"):
        vector_store.search(
            QUERY_VECTOR,
            min_score=min_score,
        )


@pytest.mark.parametrize(
    "min_score",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_adapter_rejects_non_finite_min_score(
    vector_store,
    min_score,
) -> None:
    populate_store(vector_store)

    with pytest.raises(ValueError, match="finite"):
        vector_store.search(
            QUERY_VECTOR,
            min_score=min_score,
        )


def test_adapter_accepts_integer_min_score(vector_store) -> None:
    populate_store(vector_store)

    # Zero is a valid integer threshold. It retains all results
    # whose cosine similarity is non-negative.
    results = vector_store.search(
        QUERY_VECTOR,
        limit=10,
        min_score=0,
    )

    assert [result.chunk_id for result in results] == [
        "identical",
        "high",
        "orthogonal",
    ]


@pytest.mark.parametrize(
    ("requested_threshold", "expected_predecessor"),
    [
        (-0.8, -0.800000011920929),
        (0.0, -1.401298464324817e-45),
        (0.8, 0.7999999523162842),
        (0.8000000001, 0.7999999523162842),
        (1.0, 0.9999999403953552),
    ],
)

def test_qdrant_inclusive_threshold_float32_conversion(
    requested_threshold: float,
    expected_predecessor: float,
) -> None:
    actual = QdrantVectorStore._inclusive_score_threshold(
        requested_threshold
    )

    assert actual == expected_predecessor
    assert actual < requested_threshold


def test_qdrant_uses_requested_top_k_with_native_threshold(
    monkeypatch,
) -> None:
    client = QdrantClient(":memory:")

    store = QdrantVectorStore(
        vector_size=VECTOR_SIZE,
        model_name=MODEL_NAME,
        collection_name="bounded_threshold_test",
        client=client,
    )

    try:
        populate_store(store)

        captured_arguments = {}
        original_query_points = client.query_points

        def query_points_spy(*args, **kwargs):
            captured_arguments.update(kwargs)
            return original_query_points(*args, **kwargs)

        monkeypatch.setattr(
            client,
            "query_points",
            query_points_spy,
        )

        # A count call would indicate the old full-collection strategy.
        def unexpected_count(*args, **kwargs):
            raise AssertionError(
                "Threshold search must not count the entire collection."
            )

        monkeypatch.setattr(client, "count", unexpected_count)

        results = store.search(
            QUERY_VECTOR,
            limit=2,
            min_score=0.5,
        )

        assert [result.chunk_id for result in results] == [
            "identical",
            "high",
        ]

        assert captured_arguments["limit"] == 2
        assert captured_arguments["score_threshold"] is not None
        assert captured_arguments["score_threshold"] < 0.5

    finally:
        client.close()


def test_qdrant_preserves_non_representable_positive_boundary() -> None:
    client = QdrantClient(":memory:")

    store = QdrantVectorStore(
        vector_size=VECTOR_SIZE,
        model_name=MODEL_NAME,
        collection_name="non_representable_boundary_test",
        client=client,
    )

    try:
        populate_store(store)

        # Qdrant represents the cosine score for this vector as a float32
        # value slightly above the requested Python float threshold.
        threshold = 0.8000000001

        results = store.search(
            QUERY_VECTOR,
            limit=10,
            min_score=threshold,
        )

        high_result = next(
            result
            for result in results
            if result.chunk_id == "high"
        )

        assert high_result.score >= threshold

    finally:
        client.close()


class FakeEmbedder:
    """Return a deterministic query embedding."""

    def __init__(self) -> None:
        self.received_texts: list[str] | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.received_texts = texts
        return [list(QUERY_VECTOR) for _ in texts]


def make_service(
    store: InMemoryVectorStore | None = None,
    embedder: FakeEmbedder | None = None,
) -> tuple[VectorStoreService, FakeEmbedder]:
    """Construct the service and expose its fake embedder for assertions."""

    selected_embedder = embedder or FakeEmbedder()

    service = VectorStoreService(
        vector_store=store or InMemoryVectorStore(),
        embedder=selected_embedder,
        model_name=MODEL_NAME,
    )

    return service, selected_embedder


def test_application_service_forwards_min_score() -> None:
    store = InMemoryVectorStore()
    populate_store(store)

    service, embedder = make_service(store=store)

    results = service.search(
        "Find highly similar material",
        limit=10,
        min_score=0.9,
    )

    assert embedder.received_texts == ["Find highly similar material"]
    assert [result.chunk_id for result in results] == ["identical"]


def test_application_service_combines_filters_and_min_score() -> None:
    store = InMemoryVectorStore()
    populate_store(store)

    service, _ = make_service(store=store)

    results = service.search(
        "Find high-category material",
        filters=VectorSearchFilter(
            metadata={"category": "high"},
        ),
        min_score=0.9,
    )

    assert [result.chunk_id for result in results] == ["identical"]


@pytest.mark.parametrize(
    "min_score",
    [
        True,
        False,
        "0.5",
        object(),
    ],
)
def test_application_service_rejects_non_numeric_min_score(
    min_score,
) -> None:
    service, embedder = make_service()

    with pytest.raises(TypeError, match="Minimum score"):
        service.search(
            "sample query",
            min_score=min_score,
        )

    # Invalid thresholds are rejected before invoking the embedder.
    assert embedder.received_texts is None


@pytest.mark.parametrize(
    "min_score",
    [
        math.nan,
        math.inf,
        -math.inf,
    ],
)
def test_application_service_rejects_non_finite_min_score(
    min_score,
) -> None:
    service, embedder = make_service()

    with pytest.raises(ValueError, match="finite"):
        service.search(
            "sample query",
            min_score=min_score,
        )

    assert embedder.received_texts is None
