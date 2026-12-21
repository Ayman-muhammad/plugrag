
"""Tests for the Sentence Transformers embedding adapter."""

import numpy as np
import pytest
import torch

from plugrag.domain.exceptions import (
    EmbeddingProviderError,
    PlugRAGOperationalError,
)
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


@pytest.mark.parametrize(
    "operational_exception",
    [
        torch.OutOfMemoryError("simulated accelerator memory exhaustion"),
        torch.AcceleratorError("simulated accelerator failure"),
    ],
    ids=["out-of-memory", "accelerator-error"],
)
def test_recognized_torch_failures_become_embedding_provider_errors(
    operational_exception,
):
    class FailingModel:
        def encode(self, *args, **kwargs):
            raise operational_exception

    embedder = SentenceTransformerEmbedder(model=FailingModel())

    with pytest.raises(EmbeddingProviderError) as exc_info:
        embedder.embed(["First sentence"])

    assert isinstance(
        exc_info.value,
        PlugRAGOperationalError,
    )
    assert exc_info.value.__cause__ is operational_exception


def test_unrecognized_runtime_error_is_not_translated():
    original_error = RuntimeError("unexpected model implementation failure")

    class FailingModel:
        def encode(self, *args, **kwargs):
            raise original_error

    embedder = SentenceTransformerEmbedder(model=FailingModel())

    with pytest.raises(RuntimeError) as exc_info:
        embedder.embed(["First sentence"])

    assert exc_info.value is original_error
    assert exc_info.value.__cause__ is None


def test_invalid_model_output_is_not_translated():
    class InvalidModel:
        def encode(self, *args, **kwargs):
            return np.array([0.1, 0.2, 0.3])

    embedder = SentenceTransformerEmbedder(model=InvalidModel())

    with pytest.raises(ValueError) as exc_info:
        embedder.embed(["First sentence"])

    assert not isinstance(exc_info.value, EmbeddingProviderError)
