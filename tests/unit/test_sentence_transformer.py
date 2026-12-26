"""Tests for the Sentence Transformers embedding adapter."""

from importlib import import_module
from unittest.mock import MagicMock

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

sentence_transformer_module = import_module(
    "plugrag.infrastructure.embeddings.sentence_transformer"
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
        """Return deterministic embedding vectors."""
        return np.array(
            [
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
            ],
            dtype=np.float32,
        )[: len(texts)]

    def get_sentence_embedding_dimension(self):
        """Expose the same dimension metadata as SentenceTransformer."""
        return 3


# ----------------------------------------------------------------------
# Embedding behavior
# ----------------------------------------------------------------------


def test_embed_returns_one_vector_per_text():
    """Verify one embedding vector is returned for each input."""
    embedder = SentenceTransformerEmbedder(model=FakeEmbeddingModel())

    result = embedder.embed(["First sentence", "Second sentence"])

    assert len(result) == 2


def test_embedding_vectors_have_expected_dimensions():
    """Verify vectors have the expected number of dimensions."""
    embedder = SentenceTransformerEmbedder(model=FakeEmbeddingModel())

    result = embedder.embed(["First sentence", "Second sentence"])

    assert len(result[0]) == 3
    assert len(result[1]) == 3


def test_embedding_values_are_floats():
    """Verify returned embedding values are Python floats."""
    embedder = SentenceTransformerEmbedder(model=FakeEmbeddingModel())

    result = embedder.embed(["First sentence"])

    assert all(isinstance(value, float) for value in result[0])


def test_embedding_dimension_comes_from_model_metadata():
    """Verify dimension is obtained from the underlying model."""
    embedder = SentenceTransformerEmbedder(model=FakeEmbeddingModel())

    assert embedder.embedding_dimension == 3


def test_embedding_dimension_is_read_only():
    """Verify callers cannot overwrite the dimension property."""
    embedder = SentenceTransformerEmbedder(model=FakeEmbeddingModel())

    with pytest.raises(AttributeError):
        embedder.embedding_dimension = 768


def test_empty_input_raises_value_error():
    """Reject an empty collection of input texts."""
    embedder = SentenceTransformerEmbedder(model=FakeEmbeddingModel())

    with pytest.raises(ValueError):
        embedder.embed([])


def test_blank_text_raises_value_error():
    """Reject blank input text."""
    embedder = SentenceTransformerEmbedder(model=FakeEmbeddingModel())

    with pytest.raises(ValueError):
        embedder.embed(["   "])


def test_invalid_output_shape_raises_value_error():
    """Reject model output that does not contain a vector per input."""

    class InvalidModel:
        def encode(self, *args, **kwargs):
            return np.array([0.1, 0.2, 0.3])

        def get_sentence_embedding_dimension(self):
            return 3

    embedder = SentenceTransformerEmbedder(model=InvalidModel())

    with pytest.raises(ValueError):
        embedder.embed(["First sentence"])


# ----------------------------------------------------------------------
# Model-loading configuration
# ----------------------------------------------------------------------


def test_model_loading_defaults_to_local_files_only(
    monkeypatch: pytest.MonkeyPatch,
):
    """Model loading must not download files by default."""

    fake_model = FakeEmbeddingModel()
    loader = MagicMock(return_value=fake_model)

    monkeypatch.setattr(
        sentence_transformer_module,
        "SentenceTransformer",
        loader,
    )

    embedder = SentenceTransformerEmbedder()

    loader.assert_called_once_with(
        "BAAI/bge-small-en-v1.5",
        local_files_only=True,
    )

    assert embedder._model is fake_model
    assert embedder.model_name == "BAAI/bge-small-en-v1.5"
    assert embedder.revision is None
    assert embedder.local_files_only is True


def test_model_loading_forwards_revision(
    monkeypatch: pytest.MonkeyPatch,
):
    """An explicitly configured model revision must reach the loader."""

    revision = "abcdef0123456789abcdef0123456789abcdef01"
    loader = MagicMock(return_value=FakeEmbeddingModel())

    monkeypatch.setattr(
        sentence_transformer_module,
        "SentenceTransformer",
        loader,
    )

    SentenceTransformerEmbedder(revision=revision)

    loader.assert_called_once_with(
        "BAAI/bge-small-en-v1.5",
        local_files_only=True,
        revision=revision,
    )


def test_model_loading_forwards_device(
    monkeypatch: pytest.MonkeyPatch,
):
    """An explicitly configured execution device must reach the loader."""

    loader = MagicMock(return_value=FakeEmbeddingModel())

    monkeypatch.setattr(
        sentence_transformer_module,
        "SentenceTransformer",
        loader,
    )

    SentenceTransformerEmbedder(device="cpu")

    loader.assert_called_once_with(
        "BAAI/bge-small-en-v1.5",
        local_files_only=True,
        device="cpu",
    )


def test_model_loading_forwards_all_explicit_options(
    monkeypatch: pytest.MonkeyPatch,
):
    """Forward model identity, revision, device, and loading policy."""

    model_name = "BAAI/bge-small-en-v1.5"
    revision = "abcdef0123456789abcdef0123456789abcdef01"
    loader = MagicMock(return_value=FakeEmbeddingModel())

    monkeypatch.setattr(
        sentence_transformer_module,
        "SentenceTransformer",
        loader,
    )

    SentenceTransformerEmbedder(
        model_name=model_name,
        device="cpu",
        revision=revision,
        local_files_only=False,
    )

    loader.assert_called_once_with(
        model_name,
        local_files_only=False,
        device="cpu",
        revision=revision,
    )


def test_model_loading_can_explicitly_disable_local_only_mode(
    monkeypatch: pytest.MonkeyPatch,
):
    """An explicit override must be forwarded without being ignored."""

    loader = MagicMock(return_value=FakeEmbeddingModel())

    monkeypatch.setattr(
        sentence_transformer_module,
        "SentenceTransformer",
        loader,
    )

    embedder = SentenceTransformerEmbedder(
        local_files_only=False,
    )

    loader.assert_called_once_with(
        "BAAI/bge-small-en-v1.5",
        local_files_only=False,
    )

    assert embedder.local_files_only is False


def test_injected_model_bypasses_real_model_loader(
    monkeypatch: pytest.MonkeyPatch,
):
    """Dependency injection must not initialize a real model."""

    fake_model = FakeEmbeddingModel()
    loader = MagicMock()

    monkeypatch.setattr(
        sentence_transformer_module,
        "SentenceTransformer",
        loader,
    )

    embedder = SentenceTransformerEmbedder(model=fake_model)

    loader.assert_not_called()
    assert embedder._model is fake_model
    assert embedder.embedding_dimension == 3


@pytest.mark.parametrize(
    "revision",
    [
        "",
        "   ",
    ],
    ids=["empty-revision", "blank-revision"],
)
def test_invalid_revision_raises_value_error(revision):
    """Reject empty or whitespace-only model revisions."""

    with pytest.raises(ValueError):
        SentenceTransformerEmbedder(
            model=FakeEmbeddingModel(),
            revision=revision,
        )


@pytest.mark.parametrize(
    "revision",
    [
        123,
        True,
        object(),
    ],
    ids=["integer-revision", "boolean-revision", "object-revision"],
)
def test_non_string_revision_is_rejected(revision):
    """Reject revision values that are not strings or None."""

    with pytest.raises((TypeError, ValueError)):
        SentenceTransformerEmbedder(
            model=FakeEmbeddingModel(),
            revision=revision,
        )


@pytest.mark.parametrize(
    "local_files_only",
    [
        None,
        1,
        0,
        "true",
        "false",
        [],
    ],
    ids=[
        "none",
        "integer-one",
        "integer-zero",
        "string-true",
        "string-false",
        "list",
    ],
)
def test_invalid_local_files_only_value_is_rejected(local_files_only):
    """Require an actual boolean for the local-only loading policy."""

    with pytest.raises((TypeError, ValueError)):
        SentenceTransformerEmbedder(
            model=FakeEmbeddingModel(),
            local_files_only=local_files_only,
        )


def test_invalid_model_name_is_rejected():
    """Reject an empty or whitespace-only model identifier."""

    with pytest.raises(ValueError):
        SentenceTransformerEmbedder(
            model_name="   ",
            model=FakeEmbeddingModel(),
        )


# ----------------------------------------------------------------------
# Model execution failures
# ----------------------------------------------------------------------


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
    """Translate recognized accelerator failures into domain errors."""

    class FailingModel:
        def encode(self, *args, **kwargs):
            raise operational_exception

        def get_sentence_embedding_dimension(self):
            return 3

    embedder = SentenceTransformerEmbedder(model=FailingModel())

    with pytest.raises(EmbeddingProviderError) as exc_info:
        embedder.embed(["First sentence"])

    assert isinstance(
        exc_info.value,
        PlugRAGOperationalError,
    )
    assert exc_info.value.__cause__ is operational_exception


def test_unrecognized_runtime_error_is_not_translated():
    """Preserve unexpected model implementation failures."""
    original_error = RuntimeError("unexpected model implementation failure")

    class FailingModel:
        def encode(self, *args, **kwargs):
            raise original_error

        def get_sentence_embedding_dimension(self):
            return 3

    embedder = SentenceTransformerEmbedder(model=FailingModel())

    with pytest.raises(RuntimeError) as exc_info:
        embedder.embed(["First sentence"])

    assert exc_info.value is original_error
    assert exc_info.value.__cause__ is None


def test_invalid_model_output_is_not_translated():
    """Do not disguise malformed output as provider unavailability."""

    class InvalidModel:
        def encode(self, *args, **kwargs):
            return np.array([0.1, 0.2, 0.3])

        def get_sentence_embedding_dimension(self):
            return 3

    embedder = SentenceTransformerEmbedder(model=InvalidModel())

    with pytest.raises(ValueError) as exc_info:
        embedder.embed(["First sentence"])

    assert not isinstance(exc_info.value, EmbeddingProviderError)


def test_missing_dimension_metadata_raises_type_error():
    """Reject models that do not implement dimension metadata."""

    class ModelWithoutDimensionMetadata:
        def encode(self, *args, **kwargs):
            return np.array([[0.1, 0.2, 0.3]], dtype=np.float32)

    embedder = SentenceTransformerEmbedder(
        model=ModelWithoutDimensionMetadata()
    )

    with pytest.raises(TypeError, match="does not expose"):
        _ = embedder.embedding_dimension


@pytest.mark.parametrize(
    "dimension",
    [None, 0, -1, True, 3.5, "3"],
)
def test_invalid_dimension_metadata_raises_value_error(dimension):
    """Reject invalid dimensions reported by the underlying model."""

    class InvalidDimensionModel:
        def encode(self, *args, **kwargs):
            return np.array([[0.1, 0.2, 0.3]], dtype=np.float32)

        def get_sentence_embedding_dimension(self):
            return dimension

    embedder = SentenceTransformerEmbedder(model=InvalidDimensionModel())

    with pytest.raises(ValueError, match="invalid embedding dimension"):
        _ = embedder.embedding_dimension


def test_output_dimension_must_match_model_metadata():
    """Reject vectors inconsistent with the model's dimension metadata."""

    class MismatchedModel:
        def encode(self, *args, **kwargs):
            return np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32)

        def get_sentence_embedding_dimension(self):
            return 3

    embedder = SentenceTransformerEmbedder(model=MismatchedModel())

    with pytest.raises(ValueError, match="output dimension"):
        embedder.embed(["First sentence"])
