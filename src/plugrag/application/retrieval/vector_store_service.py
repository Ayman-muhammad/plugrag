"""
Application service for vector indexing and semantic retrieval.

Responsibilities:
    - Validate embedded chunks before indexing.
    - Enforce embedding model consistency.
    - Delete all indexed chunks belonging to one document.
    - Delete all indexed chunks originating from one source file.
    - Embed natural-language search queries.
    - Validate optional retrieval filters and score thresholds.
    - Delegate persistence, filtering, and similarity ranking to VectorStore.
    - Return structured retrieval results.

The service depends only on domain interfaces and domain models.
It does not depend on a particular infrastructure adapter.
"""

from collections.abc import Sequence
from math import isfinite

from plugrag.domain.interfaces import TextEmbedder, VectorStore
from plugrag.domain.models import (
    EmbeddedChunk,
    VectorSearchFilter,
    VectorSearchResult,
)


class VectorStoreService:
    """
    Coordinate vector indexing, deletion, and semantic search.

    Args:
        vector_store:
            Any implementation of the domain VectorStore contract.
        embedder:
            Any implementation of the domain TextEmbedder contract.
        model_name:
            Exact model identity used for both indexing and querying.

    Indexing accepts already-generated EmbeddedChunk objects.

    Document deletion operates on the document ID shared by its chunks.

    Source deletion operates on the exact source path preserved in
    each chunk's ingestion provenance metadata.

    Querying generates an embedding from the supplied natural-language
    query using the configured embedder.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: TextEmbedder,
        model_name: str,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Embedding model name cannot be empty.")

        self._vector_store = vector_store
        self._embedder = embedder
        self._model_name = model_name.strip()

    def index_chunks(
        self,
        embedded_chunks: Sequence[EmbeddedChunk],
    ) -> int:
        """
        Insert or update a collection of embedded chunks.

        The complete input is validated before the store is called.

        Returns:
            Number of chunks submitted for indexing.

        Raises:
            TypeError: If the collection contains invalid objects.
            ValueError: If identifiers or model identities are invalid.
        """

        if not isinstance(embedded_chunks, (list, tuple)):
            raise TypeError(
                "Embedded chunks must be supplied as a list or tuple."
            )

        batch = tuple(embedded_chunks)

        seen_ids: set[str] = set()

        for index, embedded_chunk in enumerate(batch):
            if not isinstance(embedded_chunk, EmbeddedChunk):
                raise TypeError(
                    f"Item at index {index} must be an EmbeddedChunk instance."
                )

            if embedded_chunk.chunk_id in seen_ids:
                raise ValueError(
                    "Duplicate chunk ID encountered: "
                    f"{embedded_chunk.chunk_id!r}."
                )

            if embedded_chunk.model_name != self._model_name:
                raise ValueError(
                    f"Chunk {embedded_chunk.chunk_id!r} uses model "
                    f"{embedded_chunk.model_name!r}; expected "
                    f"{self._model_name!r}."
                )

            seen_ids.add(embedded_chunk.chunk_id)

        if not batch:
            return 0

        self._vector_store.upsert_many(batch)

        return len(batch)

    def delete_document(self, document_id: str) -> None:
        """
        Delete every indexed chunk belonging to one document.

        The operation delegates to the VectorStore contract, allowing
        each storage adapter to implement deletion using its native
        capabilities.

        Deleting an unknown document ID is a no-op.

        Args:
            document_id:
                Non-empty document identifier shared by its indexed chunks.

        Raises:
            TypeError:
                If document_id is not a string.
            ValueError:
                If document_id is empty or contains only whitespace.
            VectorStoreError:
                If the underlying storage adapter reports an operational
                failure.
        """

        if not isinstance(document_id, str):
            raise TypeError("Document ID must be a string.")

        if not document_id.strip():
            raise ValueError("Document ID cannot be empty.")

        self._vector_store.delete_by_document_id(document_id)

    def delete_source_path(self, source_path: str) -> None:
        """
        Delete every indexed chunk originating from one source file.

        A single uploaded file may produce multiple extracted documents,
        each with its own document ID. Deleting by source path removes
        the chunks belonging to all those extracted documents.

        The exact source path is matched against the ingestion provenance
        stored in each chunk:

            metadata["ingestion"]["source_path"]

        The service does not resolve, normalize, or otherwise modify
        the path. Callers must supply the exact path used during ingestion.

        Deleting an unknown source path is a no-op.

        Args:
            source_path:
                Exact, non-empty source path associated with the file.

        Raises:
            TypeError:
                If source_path is not a string.
            ValueError:
                If source_path is empty or contains only whitespace.
            VectorStoreError:
                If the underlying storage adapter reports an operational
                failure.
        """

        if not isinstance(source_path, str):
            raise TypeError("Source path must be a string.")

        if not source_path.strip():
            raise ValueError("Source path cannot be empty.")

        self._vector_store.delete_by_source_path(source_path)

    @staticmethod
    def _validate_min_score(min_score: float | None) -> float | None:
        """
        Validate and normalize an optional minimum similarity score.

        The value must be a finite integer or float. Booleans are
        explicitly rejected even though bool is a subclass of int.

        No universal numeric range is imposed here. The configured
        vector metric defines the interpretation of its scores.
        """

        if min_score is None:
            return None

        if isinstance(min_score, bool) or not isinstance(
            min_score,
            (int, float),
        ):
            raise TypeError("Minimum score must be a numeric value or None.")

        normalized_score = float(min_score)

        if not isfinite(normalized_score):
            raise ValueError("Minimum score must be finite.")

        return normalized_score

    def search(
        self,
        query: str,
        limit: int = 5,
        filters: VectorSearchFilter | None = None,
        min_score: float | None = None,
    ) -> tuple[VectorSearchResult, ...]:
        """
        Search for chunks semantically similar to a natural-language query.

        The configured embedding model converts the query into a vector.
        The vector store performs filtering, thresholding, and similarity
        retrieval.

        Args:
            query:
                Non-empty natural-language search query.
            limit:
                Maximum number of matching results to return.
            filters:
                Optional exact-match constraints on source,
                document ID, and top-level metadata fields.
            min_score:
                Optional inclusive minimum similarity score. Results
                below this score are excluded.

        Returns:
            Similarity-ranked search results.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit <= 0
        ):
            raise ValueError("Search limit must be a positive integer.")

        if filters is not None and not isinstance(filters, VectorSearchFilter):
            raise TypeError("Filters must be a VectorSearchFilter instance or None.")

        normalized_min_score = self._validate_min_score(min_score)

        vectors = self._embedder.embed([query.strip()])

        if not isinstance(vectors, (list, tuple)):
            raise TypeError(
                "Embedding provider must return a list or tuple of vectors."
            )

        if len(vectors) != 1:
            raise ValueError(
                "Embedding provider must return exactly one vector for a query."
            )

        query_vector = vectors[0]

        if not isinstance(query_vector, (list, tuple)):
            raise TypeError("Embedding provider returned an invalid query vector.")

        if not query_vector:
            raise ValueError("Embedding provider returned an empty query vector.")

        for index, value in enumerate(query_vector):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"Query vector value at index {index} must be numeric."
                )

            if not isfinite(float(value)):
                raise ValueError(
                    f"Query vector value at index {index} must be finite."
                )

        return self._vector_store.search(
            query_vector=query_vector,
            limit=limit,
            filters=filters,
            min_score=normalized_min_score,
        )
