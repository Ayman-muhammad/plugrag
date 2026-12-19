
"""Unit tests for the batch embedding application service."""

import pytest

from plugrag.application.embeddings import (
    BatchEmbeddingService,
    BatchEmbeddingStatus,
    EmbeddingStatus,
)
from plugrag.domain.models import Chunk

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def make_chunk(index: int = 0) -> Chunk:
    """Create a valid test chunk with a unique identity."""
    content = f"Example content for chunk {index}."

    return Chunk(
        chunk_id=f"document_001_chunk_{index}",
        document_id="document_001",
        source="knowledge.txt",
        content=content,
        chunk_index=index,
        start_char=index * 100,
        end_char=index * 100 + len(content),
    )


class FakeEmbedder:
    """Deterministic provider substitute for application tests."""

    model_name = MODEL_NAME

    def __init__(self, vectors=None, error=None):
        self.vectors = vectors
        self.error = error
        self.received_texts = None
        self.call_count = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
        self.received_texts = texts

        if self.error is not None:
            raise self.error

        if self.vectors is not None:
            return self.vectors

        return [
            [float(index + 1), 0.2, 0.3]
            for index, _ in enumerate(texts)
        ]


def test_batch_embedding_successfully_embeds_chunks():
    chunks = [make_chunk(0), make_chunk(1)]
    embedder = FakeEmbedder()
    service = BatchEmbeddingService(embedder, MODEL_NAME)

    result = service.embed_chunks(chunks)

    assert result.status is BatchEmbeddingStatus.SUCCESS
    assert result.total_chunks == 2
    assert result.chunks_embedded == 2
    assert result.chunks_failed == 0
    assert result.dimensions == 3
    assert len(result.embedded_chunks) == 2


def test_provider_is_called_once_for_entire_batch():
    chunks = [make_chunk(0), make_chunk(1), make_chunk(2)]
    embedder = FakeEmbedder()
    service = BatchEmbeddingService(embedder, MODEL_NAME)

    service.embed_chunks(chunks)

    assert embedder.call_count == 1
    assert embedder.received_texts == [chunk.content for chunk in chunks]


def test_embedding_preserves_original_chunk_association():
    chunks = [make_chunk(0), make_chunk(1)]
    service = BatchEmbeddingService(FakeEmbedder(), MODEL_NAME)

    result = service.embed_chunks(chunks)

    assert result.embedded_chunks[0].chunk is chunks[0]
    assert result.embedded_chunks[1].chunk is chunks[1]


def test_embedding_preserves_input_order():
    chunks = [make_chunk(0), make_chunk(1), make_chunk(2)]
    service = BatchEmbeddingService(FakeEmbedder(), MODEL_NAME)

    result = service.embed_chunks(chunks)

    assert [item.chunk_id for item in result.embedded_chunks] == [
        chunk.chunk_id for chunk in chunks
    ]


def test_embedding_result_preserves_model_identity():
    service = BatchEmbeddingService(FakeEmbedder(), MODEL_NAME)

    result = service.embed_chunks([make_chunk()])

    assert result.model_name == MODEL_NAME
    assert result.embedded_chunks[0].model_name == MODEL_NAME


def test_empty_input_returns_skipped_result():
    embedder = FakeEmbedder()
    service = BatchEmbeddingService(embedder, MODEL_NAME)

    result = service.embed_chunks([])

    assert result.status is BatchEmbeddingStatus.SKIPPED
    assert result.total_chunks == 0
    assert result.chunks_embedded == 0
    assert embedder.call_count == 0


def test_provider_failure_marks_entire_batch_as_failed():
    chunks = [make_chunk(0), make_chunk(1)]
    embedder = FakeEmbedder(error=RuntimeError("Model unavailable"))
    service = BatchEmbeddingService(embedder, MODEL_NAME)

    result = service.embed_chunks(chunks)

    assert result.status is BatchEmbeddingStatus.FAILED
    assert result.chunks_failed == 2
    assert result.chunks_embedded == 0
    assert all(
        item.error_type == "RuntimeError"
        for item in result.results
    )


def test_wrong_vector_count_fails_entire_batch():
    chunks = [make_chunk(0), make_chunk(1)]
    embedder = FakeEmbedder(vectors=[[0.1, 0.2, 0.3]])
    service = BatchEmbeddingService(embedder, MODEL_NAME)

    result = service.embed_chunks(chunks)

    assert result.status is BatchEmbeddingStatus.FAILED
    assert result.chunks_failed == 2
    assert "vectors for" in result.results[0].error_message


def test_non_sequence_provider_output_fails_entire_batch():
    class InvalidEmbedder:
        def embed(self, texts):
            return None

    service = BatchEmbeddingService(InvalidEmbedder(), MODEL_NAME)

    result = service.embed_chunks([make_chunk()])

    assert result.status is BatchEmbeddingStatus.FAILED
    assert result.results[0].error_type == "TypeError"


def test_invalid_individual_vector_is_isolated():
    chunks = [make_chunk(0), make_chunk(1)]
    embedder = FakeEmbedder(
        vectors=[
            [0.1, 0.2, 0.3],
            [0.4, float("nan"), 0.6],
        ]
    )
    service = BatchEmbeddingService(embedder, MODEL_NAME)

    result = service.embed_chunks(chunks)

    assert result.status is BatchEmbeddingStatus.PARTIAL_SUCCESS
    assert result.chunks_embedded == 1
    assert result.chunks_failed == 1
    assert result.results[0].status is EmbeddingStatus.SUCCESS
    assert result.results[1].status is EmbeddingStatus.FAILED


def test_inconsistent_dimensions_are_rejected():
    chunks = [make_chunk(0), make_chunk(1)]
    embedder = FakeEmbedder(
        vectors=[
            [0.1, 0.2, 0.3],
            [0.4, 0.5],
        ]
    )
    service = BatchEmbeddingService(embedder, MODEL_NAME)

    result = service.embed_chunks(chunks)

    assert result.status is BatchEmbeddingStatus.PARTIAL_SUCCESS
    assert result.chunks_embedded == 1
    assert result.chunks_failed == 1
    assert "Inconsistent embedding dimensions" in result.results[1].error_message


def test_duplicate_chunk_ids_are_rejected_before_provider_call():
    chunk = make_chunk()
    embedder = FakeEmbedder()
    service = BatchEmbeddingService(embedder, MODEL_NAME)

    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        service.embed_chunks([chunk, chunk])

    assert embedder.call_count == 0


def test_invalid_chunk_input_is_rejected_before_provider_call():
    embedder = FakeEmbedder()
    service = BatchEmbeddingService(embedder, MODEL_NAME)

    with pytest.raises(TypeError, match="Chunk instance"):
        service.embed_chunks([make_chunk(), "invalid"])

    assert embedder.call_count == 0


def test_invalid_container_type_is_rejected():
    service = BatchEmbeddingService(FakeEmbedder(), MODEL_NAME)

    with pytest.raises(TypeError, match="list or tuple"):
        service.embed_chunks("not a collection")


def test_invalid_model_name_is_rejected():
    with pytest.raises(ValueError, match="model name"):
        BatchEmbeddingService(FakeEmbedder(), "   ")


def test_batch_duration_is_non_negative():
    service = BatchEmbeddingService(FakeEmbedder(), MODEL_NAME)

    result = service.embed_chunks([make_chunk()])

    assert result.duration_seconds >= 0


def test_failed_batch_retains_original_chunk_ids():
    chunks = [make_chunk(0), make_chunk(1)]
    embedder = FakeEmbedder(error=RuntimeError("Inference failed"))
    service = BatchEmbeddingService(embedder, MODEL_NAME)

    result = service.embed_chunks(chunks)

    assert [item.chunk_id for item in result.results] == [
        chunk.chunk_id for chunk in chunks
    ]
