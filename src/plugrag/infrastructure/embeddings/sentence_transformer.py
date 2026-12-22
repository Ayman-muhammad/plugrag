"""Sentence Transformers embedding provider adapter."""

from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from plugrag.domain.exceptions import EmbeddingProviderError


class SentenceTransformerEmbedder:
    """
    Generate text embeddings using a Sentence Transformers model.

    Default model: BAAI/bge-small-en-v1.5
    Expected output dimensions: 384

    The actual output dimension is obtained from the loaded model's
    metadata. It is never inferred by generating a sample embedding.

    Recognized PyTorch accelerator failures are translated into
    EmbeddingProviderError so application services can handle provider
    availability failures consistently.

    Input validation and malformed model output remain visible as
    TypeError or ValueError rather than being disguised as provider
    availability failures.
    """

    _OPERATIONAL_EXCEPTIONS = (
        torch.OutOfMemoryError,
        torch.AcceleratorError,
    )

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str | None = None,
        model: Any | None = None,
    ) -> None:
        """Initialize the embedding adapter.

        Model construction is intentionally outside the per-request
        operational exception boundary. Initialization failures occur
        before an embedding operation can be submitted.
        """
        self.model_name = model_name

        if model is not None:
            self._model = model
        elif device is not None:
            self._model = SentenceTransformer(
                model_name,
                device=device,
            )
        else:
            self._model = SentenceTransformer(model_name)

    @property
    def embedding_dimension(self) -> int:
        """Return the actual output dimension reported by the model.

        Raises:
            TypeError: If the model does not expose the required
                dimension metadata method.
            ValueError: If the model reports an invalid dimension.
        """
        dimension_getter = getattr(
            self._model,
            "get_sentence_embedding_dimension",
            None,
        )

        if not callable(dimension_getter):
            raise TypeError(
                "The embedding model does not expose "
                "sentence embedding dimension metadata."
            )

        dimension = dimension_getter()

        # bool is an int subclass, so reject it explicitly.
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension <= 0
        ):
            raise ValueError(
                "The embedding model reported an invalid embedding "
                "dimension."
            )

        return dimension


    def embed(self, texts: list[str]) -> list[list[float]]:
        """Convert input texts into numerical embedding vectors.

        Raises:
            ValueError: If the input is empty, contains blank strings,
                or the model returns malformed or non-finite output.
            EmbeddingProviderError: If a recognized PyTorch accelerator
                failure prevents embedding generation.
        """
        if not texts:
            raise ValueError("Texts cannot be empty.")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every input must be a non-empty string.")

        # Translate only recognized accelerator failures originating
        # from the model inference operation.
        try:
            embeddings = self._model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )
        except self._OPERATIONAL_EXCEPTIONS as exc:
            raise EmbeddingProviderError(
                "The embedding provider could not complete inference."
            ) from exc

        # Keep output conversion and validation outside the exception
        # boundary. Invalid model output is a contract violation, not
        # necessarily an infrastructure availability failure.
        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError(
                "Embedding model returned an unexpected output shape."
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "Embedding model returned non-finite values."
            )

        if vectors.shape[1] != self.embedding_dimension:
            raise ValueError(
                "Embedding model output dimension does not match "
                "its reported dimension metadata."
            )

        return vectors.tolist()
