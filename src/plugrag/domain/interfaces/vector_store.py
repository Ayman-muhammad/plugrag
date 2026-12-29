"""
Vector storage provider contract.

The domain defines the operations required from vector storage
implementations without depending on any concrete storage technology.

Infrastructure adapters implement this Protocol.

Possible implementations:
    - InMemoryVectorStore
    - ChromaVectorStore
    - QdrantVectorStore
    - PostgreSQLVectorStore
"""

from collections.abc import Sequence
from typing import Protocol

from plugrag.domain.models.embedded_chunk import EmbeddedChunk
from plugrag.domain.models.vector_search_filter import VectorSearchFilter
from plugrag.domain.models.vector_search_result import VectorSearchResult


class VectorStore(Protocol):
    """
    Structural contract for embedded chunk storage.

    Implementations must preserve chunk identity and provenance.

    A store must reject incompatible embedding dimensions or models.
    Batch insertion must validate the complete batch before submitting
    records to storage.
    """

    def upsert(self, embedded_chunk: EmbeddedChunk) -> None:
        """
        Insert or replace one embedded chunk.

        Chunk identity is determined by chunk_id.
        """

    def upsert_many(
        self,
        embedded_chunks: Sequence[EmbeddedChunk],
    ) -> None:
        """
        Insert or replace multiple embedded chunks.

        Implementations must validate the complete batch before
        submitting records to storage.
        """

    def get(self, chunk_id: str) -> EmbeddedChunk | None:
        """Retrieve one embedded chunk by its unique identifier."""

    def delete(self, chunk_id: str) -> bool:
        """
        Delete one chunk.

        Returns True when a record was deleted, otherwise False.
        """

    def delete_by_document_id(self, document_id: str) -> None:
        """
        Delete every stored chunk belonging to one document.

        Implementations must use the document_id associated with each
        stored chunk to identify records for deletion.

        Deleting an unknown document ID must be a no-op.

        Raises:
            TypeError:
                If document_id is not a string.
            ValueError:
                If document_id is empty or contains only whitespace.

        This operation must not delete chunks belonging to other documents.
        """

    def delete_by_source_path(self, source_path: str) -> None:
        """
        Delete every stored chunk originating from one source file.

        Implementations must match the exact source_path stored in each
        chunk's nested ingestion metadata:

            metadata["ingestion"]["source_path"]

        This operation is intended to remove all extracted documents
        and chunks produced from one uploaded file.

        Deleting an unknown source path must be a no-op.

        Raises:
            TypeError:
                If source_path is not a string.
            ValueError:
                If source_path is empty or contains only whitespace.

        This operation must not delete chunks belonging to other
        source paths. Implementations must not resolve, normalize, or
        otherwise transform the supplied path before matching.
        """

    def search(
        self,
        query_vector: Sequence[float],
        limit: int = 5,
        filters: VectorSearchFilter | None = None,
        min_score: float | None = None,
    ) -> tuple[VectorSearchResult, ...]:
        """
        Retrieve the most similar chunks satisfying optional constraints.

        Args:
            query_vector:
                Embedding vector representing the search query.
            limit:
                Maximum number of results to return.
            filters:
                Optional exact-match constraints on source,
                document ID, and top-level metadata fields.
            min_score:
                Optional inclusive minimum similarity score. Results
                with scores below this value must be excluded.

        All supplied filter conditions use AND semantics.

        Similarity thresholding and filtering must happen before
        applying the result limit.

        Results must be ordered from highest to lowest similarity.
        """

    @property
    def count(self) -> int:
        """Return the number of stored embedded chunks."""

    def clear(self) -> None:
        """Remove every stored chunk and reset store configuration."""
