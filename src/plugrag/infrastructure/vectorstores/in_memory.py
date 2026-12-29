"""
In-memory vector storage adapter.

This adapter implements the domain VectorStore contract using
a Python dictionary.

It is intended for:
    - Local development.
    - Unit and integration testing.
    - Learning vector storage and retrieval.
    - Small datasets that fit in application memory.

It is not intended to replace persistent production vector databases.

Storage characteristics:
    - Thread-safe public operations.
    - Atomic batch upserts.
    - Unique chunk IDs.
    - One embedding model per store.
    - One vector dimension per store.
    - Cosine similarity retrieval.
    - Metadata-aware exact-match filtering.
    - Optional minimum similarity score.
    - Defensive copying at storage boundaries.
"""

from collections.abc import Sequence
from copy import deepcopy
from math import isfinite, sqrt
from threading import RLock

from plugrag.domain.models import (
    EmbeddedChunk,
    VectorSearchFilter,
    VectorSearchResult,
)
from plugrag.infrastructure.embeddings.similarity import cosine_similarity


class InMemoryVectorStore:
    """
    Dictionary-backed implementation of the VectorStore contract.

    Each stored record is indexed by its chunk_id.

    The first successful insertion establishes the embedding model
    and vector dimensions for the store. Subsequent insertions must
    use the same model and dimensions.

    Upserting an existing chunk ID replaces its stored record.
    """

    def __init__(self) -> None:
        self._records: dict[str, EmbeddedChunk] = {}
        self._model_name: str | None = None
        self._dimensions: int | None = None
        self._lock = RLock()

    def upsert(self, embedded_chunk: EmbeddedChunk) -> None:
        """Insert or replace one embedded chunk."""

        self.upsert_many((embedded_chunk,))

    def upsert_many(
        self,
        embedded_chunks: Sequence[EmbeddedChunk],
    ) -> None:
        """
        Atomically insert or replace multiple embedded chunks.

        The complete batch is validated and copied before the store
        is modified. A validation failure therefore leaves existing
        records unchanged.
        """

        if not isinstance(embedded_chunks, (list, tuple)):
            raise TypeError("Embedded chunks must be supplied as a list or tuple.")

        batch = tuple(embedded_chunks)

        if not batch:
            return

        with self._lock:
            validated_records: dict[str, EmbeddedChunk] = {}

            batch_model_name: str | None = None
            batch_dimensions: int | None = None

            for index, embedded_chunk in enumerate(batch):
                if not isinstance(embedded_chunk, EmbeddedChunk):
                    raise TypeError(
                        f"Item at index {index} must be an EmbeddedChunk instance."
                    )

                if embedded_chunk.chunk_id in validated_records:
                    raise ValueError(
                        "Duplicate chunk ID encountered in batch: "
                        f"{embedded_chunk.chunk_id!r}."
                    )

                self._validate_vector(embedded_chunk.vector)

                if batch_model_name is None:
                    batch_model_name = embedded_chunk.model_name
                    batch_dimensions = embedded_chunk.dimensions
                else:
                    if embedded_chunk.model_name != batch_model_name:
                        raise ValueError(
                            "All embedded chunks in a batch must use "
                            "the same embedding model."
                        )

                    if embedded_chunk.dimensions != batch_dimensions:
                        raise ValueError(
                            "All embedded chunks in a batch must have "
                            "the same vector dimensions."
                        )

                validated_records[embedded_chunk.chunk_id] = deepcopy(
                    embedded_chunk
                )

            if (
                self._model_name is not None
                and batch_model_name != self._model_name
            ):
                raise ValueError(
                    "Embedding model does not match the model "
                    "already configured in this vector store."
                )

            if (
                self._dimensions is not None
                and batch_dimensions != self._dimensions
            ):
                raise ValueError(
                    "Embedding dimensions do not match the dimensions "
                    "already configured in this vector store."
                )

            # All validation and copying has completed successfully.
            # Only now do we modify the stored records.
            self._records.update(validated_records)

            if self._model_name is None:
                self._model_name = batch_model_name

            if self._dimensions is None:
                self._dimensions = batch_dimensions

    def get(self, chunk_id: str) -> EmbeddedChunk | None:
        """Retrieve a defensive copy of one stored chunk."""

        self._validate_chunk_id(chunk_id)

        with self._lock:
            embedded_chunk = self._records.get(chunk_id)

            if embedded_chunk is None:
                return None

            return deepcopy(embedded_chunk)

    def delete(self, chunk_id: str) -> bool:
        """
        Delete a stored chunk.

        The model and dimension configuration remain established
        until clear() is called. This prevents accidental mixing
        of embedding spaces after deletion.
        """

        self._validate_chunk_id(chunk_id)

        with self._lock:
            return self._records.pop(chunk_id, None) is not None

    def delete_by_document_id(self, document_id: str) -> None:
        """
        Delete every stored chunk belonging to one document.

        The operation is performed under the store lock so that
        other public store operations cannot observe a partially
        completed document deletion.

        The embedding model and dimension configuration remain
        established. Only clear() resets store configuration.

        Deleting an unknown document ID is a no-op.
        """

        self._validate_document_id(document_id)

        with self._lock:
            matching_chunk_ids = [
                chunk_id
                for chunk_id, embedded_chunk in self._records.items()
                if embedded_chunk.chunk.document_id == document_id
            ]

            for chunk_id in matching_chunk_ids:
                del self._records[chunk_id]

    def delete_by_source_path(self, source_path: str) -> None:
        """
        Delete every stored chunk originating from one source file.

        Source identity is read from the nested ingestion metadata:

            chunk.metadata["ingestion"]["source_path"]

        Exact string equality is used. The supplied path is not
        resolved, normalized, or otherwise transformed.

        The operation is performed under the store lock so that
        other public store operations cannot observe a partially
        completed source deletion.

        The embedding model and dimension configuration remain
        established. Only clear() resets store configuration.

        Deleting an unknown source path is a no-op.
        """

        self._validate_source_path(source_path)

        with self._lock:
            matching_chunk_ids = [
                chunk_id
                for chunk_id, embedded_chunk in self._records.items()
                if self._get_source_path(embedded_chunk) == source_path
            ]

            for chunk_id in matching_chunk_ids:
                del self._records[chunk_id]

    @staticmethod
    def _get_source_path(embedded_chunk: EmbeddedChunk) -> str | None:
        """
        Safely retrieve a chunk's source path from ingestion metadata.

        Records without valid nested ingestion metadata are treated
        as having no source path and are not matched.
        """

        metadata = embedded_chunk.chunk.metadata

        if not isinstance(metadata, dict):
            return None

        ingestion_metadata = metadata.get("ingestion")

        if not isinstance(ingestion_metadata, dict):
            return None

        source_path = ingestion_metadata.get("source_path")

        if not isinstance(source_path, str):
            return None

        return source_path

    def search(
        self,
        query_vector: Sequence[float],
        limit: int = 5,
        filters: VectorSearchFilter | None = None,
        min_score: float | None = None,
    ) -> tuple[VectorSearchResult, ...]:
        """
        Return the most similar stored chunks satisfying retrieval constraints.

        Similarity is calculated using cosine similarity.

        Filtering and minimum-score thresholding happen before sorting
        and applying the result limit. Therefore, the limit applies to
        qualifying records rather than to records that would later
        be discarded.

        The minimum score is inclusive: a result is retained when
        score >= min_score. When min_score is None, no score threshold
        is applied.

        Ties are resolved by chunk_id in ascending lexical order,
        ensuring deterministic output.
        """

        normalized_query = self._validate_vector(query_vector)

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit <= 0
        ):
            raise ValueError("Search limit must be a positive integer.")

        if filters is not None and not isinstance(filters, VectorSearchFilter):
            raise TypeError("Filters must be a VectorSearchFilter instance or None.")

        normalized_min_score = self._validate_min_score(min_score)

        with self._lock:
            if not self._records:
                return ()

            if len(normalized_query) != self._dimensions:
                raise ValueError(
                    "Query vector dimensions do not match "
                    "the dimensions configured in this store."
                )

            matching_records = (
                (chunk_id, embedded_chunk)
                for chunk_id, embedded_chunk in self._records.items()
                if self._matches_filter(embedded_chunk, filters)
            )

            scored_results = []

            for chunk_id, embedded_chunk in matching_records:
                score = cosine_similarity(
                    normalized_query,
                    embedded_chunk.vector,
                )

                # Apply the threshold before sorting and top-k selection.
                # This ensures lower-scoring records do not consume slots
                # that could be occupied by qualifying records.
                if (
                    normalized_min_score is not None
                    and score < normalized_min_score
                ):
                    continue

                scored_results.append(
                    (score, chunk_id, embedded_chunk)
                )

            scored_results.sort(
                key=lambda item: (-item[0], item[1])
            )

            return tuple(
                VectorSearchResult(
                    embedded_chunk=deepcopy(embedded_chunk),
                    score=score,
                )
                for score, _, embedded_chunk in scored_results[:limit]
            )

    @staticmethod
    def _matches_filter(
        embedded_chunk: EmbeddedChunk,
        filters: VectorSearchFilter | None,
    ) -> bool:
        """
        Determine whether a chunk satisfies every supplied condition.

        Missing metadata keys do not match a requested value.
        All conditions use exact equality and AND semantics.
        """

        if filters is None or filters.is_empty:
            return True

        chunk = embedded_chunk.chunk

        if filters.source is not None and chunk.source != filters.source:
            return False

        if (
            filters.document_id is not None
            and chunk.document_id != filters.document_id
        ):
            return False

        for key, expected_value in filters.metadata.items():
            if key not in chunk.metadata:
                return False

            if chunk.metadata[key] != expected_value:
                return False

        return True

    @staticmethod
    def _validate_min_score(
        min_score: float | None,
    ) -> float | None:
        """
        Validate and normalize an optional minimum similarity score.

        Scores are required to be finite numeric values. No fixed
        [-1, 1] restriction is imposed here; the vector store applies
        the threshold to the scores produced by its similarity metric.
        """

        if min_score is None:
            return None

        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)):
            raise TypeError("Minimum score must be a numeric value or None.")

        normalized_score = float(min_score)

        if not isfinite(normalized_score):
            raise ValueError("Minimum score must be finite.")

        return normalized_score

    @property
    def count(self) -> int:
        """Return the number of currently stored records."""

        with self._lock:
            return len(self._records)

    def clear(self) -> None:
        """Remove all records and reset the model configuration."""

        with self._lock:
            self._records.clear()
            self._model_name = None
            self._dimensions = None

    @staticmethod
    def _validate_chunk_id(chunk_id: str) -> None:
        """Validate a chunk identifier."""

        if not isinstance(chunk_id, str):
            raise TypeError("Chunk ID must be a string.")

        if not chunk_id.strip():
            raise ValueError("Chunk ID cannot be empty.")

    @staticmethod
    def _validate_document_id(document_id: str) -> None:
        """Validate a document identifier."""

        if not isinstance(document_id, str):
            raise TypeError("Document ID must be a string.")

        if not document_id.strip():
            raise ValueError("Document ID cannot be empty.")

    @staticmethod
    def _validate_source_path(source_path: str) -> None:
        """Validate a source file path."""

        if not isinstance(source_path, str):
            raise TypeError("Source path must be a string.")

        if not source_path.strip():
            raise ValueError("Source path cannot be empty.")

    @staticmethod
    def _validate_vector(
        vector: Sequence[float],
    ) -> tuple[float, ...]:
        """
        Validate and normalize a vector.

        Zero vectors are rejected because cosine similarity is
        undefined when either vector has zero magnitude.
        """

        if not isinstance(vector, (list, tuple)):
            raise TypeError("Vector must be a list or tuple.")

        if not vector:
            raise ValueError("Vector cannot be empty.")

        normalized: list[float] = []

        for index, value in enumerate(vector):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"Vector value at index {index} must be numeric."
                )

            numeric_value = float(value)

            if not isfinite(numeric_value):
                raise ValueError(
                    f"Vector value at index {index} must be finite."
                )

            normalized.append(numeric_value)

        magnitude = sqrt(sum(value**2 for value in normalized))

        if magnitude == 0:
            raise ValueError("Zero vectors cannot be stored or searched.")

        return tuple(normalized)
