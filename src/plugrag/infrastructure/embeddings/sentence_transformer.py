

from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


class SentenceTransformerEmbedder:
    """
    Generate text embeddings using a Sentence Transformers model.

    Default model: BAAI/bge-small-en-v1.5
    Output dimensions: 384
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str | None = None,
        model: Any | None = None,
    ) -> None:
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

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Convert a list of text strings into numerical vectors.
        """

        if not texts:
            raise ValueError("Texts cannot be empty.")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every input must be a non-empty string.")

        embeddings = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )

        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("Embedding model returned an unexpected output shape.")

        if not np.isfinite(vectors).all():
            raise ValueError("Embedding model returned non-finite values.")

        return vectors.tolist()
