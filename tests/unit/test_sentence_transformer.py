
import numpy as np
import pytest
from plugrag.infrastructure.embeddings.sentence_transformer import (
    SentenceTransformerEmbedder,
)


class FakeEmbeddingModel:
    """A lightweight model substitute for unit testing."""

    def encode(
        self,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=False,
    ):
        return np.array(
            [
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
            ],
            dtype=np.float32,
        )[: len(texts)]


def test_embed_returns_one_vector_per_text():
    embedder = SentenceTransformerEmbedder(
        model=FakeEmbeddingModel()
    )

    result = embedder.embed(["First sentence", "Second sentence"])

    assert len(result) == 2


def test_embedding_vectors_have_expected_dimensions():
    embedder = SentenceTransformerEmbedder(
        model=FakeEmbeddingModel()
    )

    result = embedder.embed(["First sentence", "Second sentence"])

    assert len(result[0]) == 3
    assert len(result[1]) == 3


def test_embedding_values_are_floats():
    embedder = SentenceTransformerEmbedder(
        model=FakeEmbeddingModel()
    )

    result = embedder.embed(["First sentence"])

    assert all(isinstance(value, float) for value in result[0])


def test_empty_input_raises_value_error():
    embedder = SentenceTransformerEmbedder(
        model=FakeEmbeddingModel()
    )

    with pytest.raises(ValueError):
        embedder.embed([])


def test_blank_text_raises_value_error():
    embedder = SentenceTransformerEmbedder(
        model=FakeEmbeddingModel()
    )

    with pytest.raises(ValueError):
        embedder.embed(["   "])


def test_invalid_output_shape_raises_value_error():
    class InvalidModel:
        def encode(self, *args, **kwargs):
            return np.array([0.1, 0.2, 0.3])

    embedder = SentenceTransformerEmbedder(model=InvalidModel())

    with pytest.raises(ValueError):
        embedder.embed(["First sentence"])
