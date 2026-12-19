
"""
Vector search result domain model.

A search result associates a stored EmbeddedChunk with the similarity
score calculated between its vector and a query vector.

The result retains the original chunk, including its text and provenance.
"""

import math
from dataclasses import dataclass

from plugrag.domain.models.embedded_chunk import EmbeddedChunk


@dataclass(frozen=True, slots=True)
class VectorSearchResult:
    """
    One ranked result returned by vector similarity search.

    Attributes:
        embedded_chunk:
            Original chunk and its stored embedding.
        score:
            Cosine similarity between the query and stored vectors.
    """

    embedded_chunk: EmbeddedChunk
    score: float

    def __post_init__(self) -> None:
        """Validate the result and its similarity score."""

        if not isinstance(self.embedded_chunk, EmbeddedChunk):
            raise TypeError(
                "Vector search result requires an EmbeddedChunk instance."
            )

        if (
            isinstance(self.score, bool)
            or not isinstance(self.score, (int, float))
        ):
            raise TypeError("Similarity score must be numeric.")

        if not math.isfinite(self.score):
            raise ValueError("Similarity score must be finite.")

        object.__setattr__(self, "score", float(self.score))

    @property
    def chunk_id(self) -> str:
        """Return the identity of the retrieved chunk."""
        return self.embedded_chunk.chunk_id

    @property
    def content(self) -> str:
        """Return the original text of the retrieved chunk."""
        return self.embedded_chunk.content

    @property
    def source(self) -> str:
        """Return the source reference of the retrieved chunk."""
        return self.embedded_chunk.source
