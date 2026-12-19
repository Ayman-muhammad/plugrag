
"""Unit tests for the EmbeddedChunk domain model."""

from dataclasses import FrozenInstanceError

import pytest

from plugrag.domain.models import Chunk, EmbeddedChunk


@pytest.fixture
def sample_chunk() -> Chunk:
    """Create a representative source chunk."""
    return Chunk(
        chunk_id="document_001_chunk_0",
        document_id="document_001",
        source="knowledge.txt",
        content="Retrieval-Augmented Generation combines retrieval and generation.",
        chunk_index=0,
        start_char=0,
        end_char=65,
        metadata={"file_extension": ".txt"},
    )


def test_embedded_chunk_preserves_original_chunk(sample_chunk: Chunk) -> None:
    embedded = EmbeddedChunk(
        chunk=sample_chunk,
        vector=(0.1, 0.2, 0.3),
        model_name="BAAI/bge-small-en-v1.5",
    )

    assert embedded.chunk is sample_chunk


def test_embedded_chunk_exposes_chunk_identity(sample_chunk: Chunk) -> None:
    embedded = EmbeddedChunk(
        chunk=sample_chunk,
        vector=(0.1, 0.2, 0.3),
        model_name="BAAI/bge-small-en-v1.5",
    )

    assert embedded.chunk_id == sample_chunk.chunk_id
    assert embedded.document_id == sample_chunk.document_id
    assert embedded.source == sample_chunk.source
    assert embedded.content == sample_chunk.content


def test_embedded_chunk_reports_vector_dimensions(sample_chunk: Chunk) -> None:
    embedded = EmbeddedChunk(
        chunk=sample_chunk,
        vector=(0.1, 0.2, 0.3, 0.4),
        model_name="test-model",
    )

    assert embedded.dimensions == 4


def test_embedded_chunk_converts_vector_to_immutable_tuple(
    sample_chunk: Chunk,
) -> None:
    embedded = EmbeddedChunk(
        chunk=sample_chunk,
        vector=[0.1, 0.2, 0.3],
        model_name="test-model",
    )

    assert isinstance(embedded.vector, tuple)
    assert embedded.vector == (0.1, 0.2, 0.3)


def test_embedded_chunk_converts_numeric_values_to_float(
    sample_chunk: Chunk,
) -> None:
    embedded = EmbeddedChunk(
        chunk=sample_chunk,
        vector=(1, 2, 3),
        model_name="test-model",
    )

    assert embedded.vector == (1.0, 2.0, 3.0)
    assert all(isinstance(value, float) for value in embedded.vector)


def test_embedded_chunk_rejects_empty_vector(sample_chunk: Chunk) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        EmbeddedChunk(
            chunk=sample_chunk,
            vector=(),
            model_name="test-model",
        )


def test_embedded_chunk_rejects_invalid_vector_type(
    sample_chunk: Chunk,
) -> None:
    with pytest.raises(TypeError, match="tuple or list"):
        EmbeddedChunk(
            chunk=sample_chunk,
            vector="invalid",
            model_name="test-model",
        )


@pytest.mark.parametrize("invalid_value", ["invalid", None, True])
def test_embedded_chunk_rejects_non_numeric_values(
    sample_chunk: Chunk,
    invalid_value: object,
) -> None:
    with pytest.raises(TypeError, match="must be numeric"):
        EmbeddedChunk(
            chunk=sample_chunk,
            vector=(0.1, invalid_value, 0.3),
            model_name="test-model",
        )


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
def test_embedded_chunk_rejects_non_finite_values(
    sample_chunk: Chunk,
    invalid_value: float,
) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        EmbeddedChunk(
            chunk=sample_chunk,
            vector=(0.1, invalid_value, 0.3),
            model_name="test-model",
        )


@pytest.mark.parametrize("model_name", ["", "   ", None])
def test_embedded_chunk_rejects_invalid_model_name(
    sample_chunk: Chunk,
    model_name: str | None,
) -> None:
    with pytest.raises(ValueError, match="model name"):
        EmbeddedChunk(
            chunk=sample_chunk,
            vector=(0.1, 0.2),
            model_name=model_name,
        )


def test_embedded_chunk_rejects_invalid_chunk() -> None:
    with pytest.raises(TypeError, match="valid Chunk"):
        EmbeddedChunk(
            chunk="not-a-chunk",
            vector=(0.1, 0.2),
            model_name="test-model",
        )


def test_embedded_chunk_is_immutable(sample_chunk: Chunk) -> None:
    embedded = EmbeddedChunk(
        chunk=sample_chunk,
        vector=(0.1, 0.2, 0.3),
        model_name="test-model",
    )

    with pytest.raises(FrozenInstanceError):
        embedded.model_name = "another-model"
