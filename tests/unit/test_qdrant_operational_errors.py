"""Operational exception translation tests for the Qdrant adapter."""

import sqlite3

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from plugrag.domain.exceptions import (
    PlugRAGOperationalError,
    VectorStoreError,
)
from plugrag.domain.models import Chunk, EmbeddedChunk
from plugrag.infrastructure.vectorstores.qdrant import QdrantVectorStore

MODEL_NAME = "operational-test-model"
COLLECTION_NAME = "operational_test_chunks"
VECTOR_SIZE = 3


@pytest.fixture
def client():
    """Provide an independently owned in-memory Qdrant client."""

    instance = QdrantClient(":memory:")
    yield instance
    instance.close()


@pytest.fixture
def store(client):
    """Provide an adapter backed by the injected client."""

    return QdrantVectorStore(
        vector_size=VECTOR_SIZE,
        model_name=MODEL_NAME,
        collection_name=COLLECTION_NAME,
        client=client,
    )


def make_embedded_chunk() -> EmbeddedChunk:
    """Build a valid embedded chunk for adapter operations."""

    content = "Operational test content."

    chunk = Chunk(
        chunk_id="operational-chunk",
        document_id="operational-document",
        source="operational.txt",
        content=content,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
        metadata={"category": "test"},
    )

    return EmbeddedChunk(
        chunk=chunk,
        vector=(1.0, 0.0, 0.0),
        model_name=MODEL_NAME,
    )


def test_qdrant_api_failure_is_translated_during_upsert(
    store,
    client,
    monkeypatch,
):
    original_error = ApiException("simulated Qdrant API failure")

    def fail_upsert(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(client, "upsert", fail_upsert)

    with pytest.raises(VectorStoreError) as exc_info:
        store.upsert(make_embedded_chunk())

    assert isinstance(exc_info.value, PlugRAGOperationalError)
    assert exc_info.value.__cause__ is original_error


def test_qdrant_api_failure_is_translated_during_search(
    store,
    client,
    monkeypatch,
):
    original_error = ApiException("simulated query API failure")

    def fail_query(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(client, "query_points", fail_query)

    with pytest.raises(VectorStoreError) as exc_info:
        store.search((1.0, 0.0, 0.0))

    assert exc_info.value.__cause__ is original_error


def test_qdrant_api_failure_is_translated_during_document_deletion(
    store,
    client,
    monkeypatch,
):
    original_error = ApiException(
        "simulated document deletion API failure"
    )

    def fail_delete(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(client, "delete", fail_delete)

    with pytest.raises(VectorStoreError) as exc_info:
        store.delete_by_document_id("operational-document")

    assert isinstance(exc_info.value, PlugRAGOperationalError)
    assert exc_info.value.__cause__ is original_error


def test_local_sqlite_failure_is_translated(
    store,
    client,
    monkeypatch,
):
    original_error = sqlite3.OperationalError(
        "simulated local persistence failure"
    )

    def fail_count(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(client, "count", fail_count)

    with pytest.raises(VectorStoreError) as exc_info:
        _ = store.count

    assert exc_info.value.__cause__ is original_error


def test_unrecognized_runtime_error_is_not_translated(
    store,
    client,
    monkeypatch,
):
    original_error = RuntimeError(
        "unexpected client implementation failure"
    )

    def fail_count(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(client, "count", fail_count)

    with pytest.raises(RuntimeError) as exc_info:
        _ = store.count

    assert exc_info.value is original_error
    assert exc_info.value.__cause__ is None


def test_invalid_chunk_is_rejected_before_client_operation(
    store,
    client,
    monkeypatch,
):
    original_error = ApiException("client should not be called")

    def fail_upsert(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(client, "upsert", fail_upsert)

    invalid_chunk = EmbeddedChunk(
        chunk=Chunk(
            chunk_id="invalid-dimension-chunk",
            document_id="document",
            source="sample.txt",
            content="Invalid vector.",
            chunk_index=0,
            start_char=0,
            end_char=15,
            metadata={},
        ),
        vector=(1.0, 0.0),
        model_name=MODEL_NAME,
    )

    with pytest.raises(ValueError, match="dimensions"):
        store.upsert(invalid_chunk)


def test_invalid_search_vector_is_not_translated(
    store,
    client,
    monkeypatch,
):
    original_error = ApiException("client should not be called")

    def fail_query(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(client, "query_points", fail_query)

    with pytest.raises(ValueError, match="dimensions"):
        store.search((1.0, 0.0))

    assert original_error.__cause__ is None


def test_health_check_succeeds_when_collection_exists(store):
    """An existing configured collection passes the dependency check."""

    assert store.health_check() is None


def test_health_check_translates_missing_collection(store, client):
    """A genuinely missing local collection becomes an operational error."""

    client.delete_collection(collection_name=COLLECTION_NAME)

    with pytest.raises(
        VectorStoreError,
        match="Configured Qdrant collection is unavailable",
    ) as exc_info:
        store.health_check()

    assert isinstance(exc_info.value, PlugRAGOperationalError)
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert str(exc_info.value.__cause__) == (
        f"Collection {COLLECTION_NAME} not found"
    )


def test_health_check_translates_qdrant_api_failure(
    store,
    client,
    monkeypatch,
):
    original_error = ApiException("simulated health-check API failure")

    def fail_get_collection(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(client, "get_collection", fail_get_collection)

    with pytest.raises(VectorStoreError) as exc_info:
        store.health_check()

    assert exc_info.value.__cause__ is original_error


def test_health_check_translates_local_sqlite_failure(
    store,
    client,
    monkeypatch,
):
    original_error = sqlite3.OperationalError(
        "simulated health-check persistence failure"
    )

    def fail_get_collection(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(client, "get_collection", fail_get_collection)

    with pytest.raises(VectorStoreError) as exc_info:
        store.health_check()

    assert exc_info.value.__cause__ is original_error


def test_health_check_does_not_translate_unexpected_runtime_error(
    store,
    client,
    monkeypatch,
):
    original_error = RuntimeError(
        "unexpected health-check implementation failure"
    )

    def fail_get_collection(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(client, "get_collection", fail_get_collection)

    with pytest.raises(RuntimeError) as exc_info:
        store.health_check()

    assert exc_info.value is original_error
    assert exc_info.value.__cause__ is None


def test_health_check_does_not_translate_unrelated_value_error(
    store,
    client,
    monkeypatch,
):
    original_error = ValueError("invalid collection response")

    def fail_get_collection(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(client, "get_collection", fail_get_collection)

    with pytest.raises(ValueError) as exc_info:
        store.health_check()

    assert exc_info.value is original_error
    assert exc_info.value.__cause__ is None
