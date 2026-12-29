"""
Qdrant vector storage adapter.

This adapter implements the domain VectorStore contract using Qdrant.

Capabilities:
    - Persistent local storage without a separate Qdrant server.
    - Injected Qdrant clients for testing and server deployments.
    - Deterministic mapping from PlugRAG chunk IDs to Qdrant UUIDs.
    - Preservation of chunk content and provenance in point payloads.
    - Cosine-similarity search.
    - Exact-match payload filtering.
    - Inclusive minimum similarity score filtering.
    - Batch upserts after complete input validation.
    - Document-level chunk deletion.
    - Source-file-level chunk deletion.
    - Read-only collection availability checks.
    - Explicit resource ownership and lifecycle management.

Architectural boundaries:
    - The domain layer does not import Qdrant.
    - The application layer continues to use the VectorStore interface.
    - Qdrant-specific IDs, filters, and payload formats remain inside
      this infrastructure adapter.
    - Recognized Qdrant API and local SQLite operational failures are
      translated into the domain-owned VectorStoreError.
    - Input validation and malformed stored data remain visible.

Resource ownership:
    - A client constructed by this adapter is owned by the adapter.
    - An injected client remains owned by its creator.
    - Failed collection initialization releases an internally owned
      client before propagating the original initialization failure.
    - Cleanup failures never replace the original initialization error.

Batch-write note:
    Input validation is completed before submitting a batch. Qdrant receives
    the batch as one upsert operation, but this adapter does not claim a
    distributed transaction guarantee for remote Qdrant deployments.

Threshold-search note:
    Qdrant's native score_threshold is strict: a point must have a score
    greater than the supplied threshold.

    PlugRAG's domain contract requires an inclusive comparison:
        score >= min_score

    For cosine scores, Qdrant uses float32 precision. This adapter therefore
    computes the immediately preceding float32 value and supplies it as the
    native threshold. The exact inclusive comparison is still applied locally
    as a defensive check.

    This allows Qdrant to apply top-k efficiently without retrieving the
    entire collection when a minimum score is supplied.
"""

from __future__ import annotations

import json
import math
import sqlite3
import struct
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Self
from uuid import UUID, uuid5

from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.exceptions import ApiException

from plugrag.domain.exceptions import VectorStoreError
from plugrag.domain.interfaces.vector_store import VectorStore
from plugrag.domain.models.chunk import Chunk
from plugrag.domain.models.embedded_chunk import EmbeddedChunk
from plugrag.domain.models.vector_search_filter import VectorSearchFilter
from plugrag.domain.models.vector_search_result import VectorSearchResult

# Fixed namespace makes UUID generation stable across application restarts.
# Do not change this value after storing production data.
_CHUNK_UUID_NAMESPACE = UUID("f4c2e0e8-7d61-4c4d-9f0d-8c4a0d7b21e3")


class _OperationalQdrantClient:
    """Translate recognized failures from Qdrant client operations.

    This private boundary keeps third-party exception handling out of the
    storage algorithms.

    Only verified operational exception families are translated:
        - ApiException: Qdrant HTTP/API and response-handling failures.
        - sqlite3.Error: local Qdrant SQLite persistence failures.

    Other exceptions deliberately propagate unchanged. In particular,
    TypeError and ValueError must not be disguised as availability failures.
    """

    def __init__(self, client: QdrantClient) -> None:
        self._client = client

    def __getattr__(self, name: str) -> Any:
        """Expose client attributes and guard callable operations."""

        attribute = getattr(self._client, name)

        if not callable(attribute):
            return attribute

        def execute(*args: Any, **kwargs: Any) -> Any:
            try:
                return attribute(*args, **kwargs)
            except (ApiException, sqlite3.Error) as exc:
                raise VectorStoreError(
                    f"Qdrant client operation {name!r} failed."
                ) from exc

        return execute


class QdrantVectorStore(VectorStore):
    """Qdrant-backed implementation of the PlugRAG VectorStore interface.

    Args:
        vector_size:
            Expected embedding dimension. Must match the configured embedder.
        model_name:
            Exact embedding model identifier used by this collection.
        path:
            Persistent local database directory. Used only when no client
            is injected.
        collection_name:
            Qdrant collection used to store embedded chunks.
        client:
            Optional existing Qdrant client. When supplied, this adapter
            does not own or close the client.
    """

    def __init__(
        self,
        *,
        vector_size: int,
        model_name: str,
        path: str | Path = "data/qdrant",
        collection_name: str = "plugrag_chunks",
        client: QdrantClient | None = None,
    ) -> None:
        # Validate configuration before allocating external resources.
        if isinstance(vector_size, bool) or not isinstance(vector_size, int):
            raise TypeError("Vector size must be an integer.")

        if vector_size <= 0:
            raise ValueError("Vector size must be greater than zero.")

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Embedding model name cannot be empty.")

        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError("Collection name cannot be empty.")

        self._vector_size = vector_size
        self._model_name = model_name.strip()
        self._collection_name = collection_name.strip()

        # Ownership is established before initialization so that cleanup
        # can make the correct decision if collection setup fails.
        self._owns_client = client is None

        if client is None:
            storage_path = Path(path)
            storage_path.mkdir(parents=True, exist_ok=True)

            try:
                qdrant_client = QdrantClient(path=str(storage_path))
            except (ApiException, sqlite3.Error) as exc:
                raise VectorStoreError(
                    "Could not initialize the local Qdrant client."
                ) from exc
        else:
            qdrant_client = client

        # Keep the underlying client private behind a consistent operational
        # exception boundary. Injected-client ownership remains unchanged.
        self._client = _OperationalQdrantClient(qdrant_client)

        # Construction is not complete until collection initialization
        # succeeds. If it fails, no caller receives this adapter and therefore
        # no caller can invoke close() on its internally owned client.
        #
        # The finally block guarantees cleanup even when initialization is
        # interrupted. suppress(Exception) prevents a cleanup failure from
        # replacing the original initialization exception.
        initialization_succeeded = False

        try:
            self._ensure_collection()
            initialization_succeeded = True
        finally:
            if not initialization_succeeded and self._owns_client:
                with suppress(Exception):
                    self._client.close()

    def _ensure_collection(self) -> None:
        """Create the collection or validate an existing collection."""

        if not self._client.collection_exists(self._collection_name):
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=models.VectorParams(
                    size=self._vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            return

        collection = self._client.get_collection(self._collection_name)
        vector_config = collection.config.params.vectors

        # This adapter deliberately supports one unnamed dense vector per point.
        if not isinstance(vector_config, models.VectorParams):
            raise TypeError(
                "The existing collection must use a single unnamed dense vector."
            )

        if vector_config.size != self._vector_size:
            raise ValueError(
                "Collection vector dimension mismatch: "
                f"expected {self._vector_size}, found {vector_config.size}."
            )

        if vector_config.distance != models.Distance.COSINE:
            raise ValueError(
                "The existing collection must use cosine distance."
            )

        # Validate the model identity when the collection already contains data.
        records, _ = self._client.scroll(
            collection_name=self._collection_name,
            limit=1,
            with_payload=True,
            with_vectors=False,
        )

        if records:
            payload = records[0].payload or {}
            stored_model = payload.get("model_name")

            if stored_model != self._model_name:
                raise ValueError(
                    "Embedding model mismatch: "
                    f"collection uses {stored_model!r}, "
                    f"but adapter was configured for {self._model_name!r}."
                )

    def health_check(self) -> None:
        """Verify that the configured Qdrant collection is accessible.

        This is a lightweight, read-only dependency check.

        The method deliberately:
            - Inspects only the configured collection.
            - Does not count or retrieve stored points.
            - Does not write test data.
            - Does not modify collection configuration.
            - Reuses _OperationalQdrantClient for API and SQLite failures.
            - Translates only the known local missing-collection ValueError.

        Returns:
            None when the collection is accessible.

        Raises:
            VectorStoreError:
                When Qdrant reports a recognized API or local SQLite
                operational failure, or when the configured collection
                does not exist.

        Unexpected exceptions and unrelated ValueError instances are
        intentionally allowed to propagate.
        """

        try:
            self._client.get_collection(
                collection_name=self._collection_name,
            )
        except ValueError as exc:
            # The local Qdrant client reports a missing collection using this
            # exact ValueError message. Do not catch every ValueError: other
            # validation and programming errors must remain visible.
            expected_error = (
                f"Collection {self._collection_name} not found"
            )

            if str(exc) != expected_error:
                raise

            raise VectorStoreError(
                "Configured Qdrant collection is unavailable."
            ) from exc

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        """Convert an application chunk ID into a stable Qdrant UUID."""

        return str(uuid5(_CHUNK_UUID_NAMESPACE, chunk_id))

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
    def _build_query_filter(
        filters: VectorSearchFilter | None,
    ) -> models.Filter | None:
        """Translate a domain filter into a native Qdrant payload filter.

        Every condition is placed in Qdrant's `must` collection.
        Qdrant therefore requires all conditions to match.

        Domain metadata keys are top-level keys. They are translated
        into Qdrant's nested payload path using the `metadata.` prefix.
        """

        if filters is None or filters.is_empty:
            return None

        conditions: list[models.FieldCondition] = []

        if filters.source is not None:
            conditions.append(
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(value=filters.source),
                )
            )

        if filters.document_id is not None:
            conditions.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=filters.document_id),
                )
            )

        for key, value in filters.metadata.items():
            conditions.append(
                models.FieldCondition(
                    key=f"metadata.{key}",
                    match=models.MatchValue(value=value),
                )
            )

        return models.Filter(must=conditions)

    @staticmethod
    def _validate_min_score(min_score: float | None) -> float | None:
        """Validate and normalize an optional minimum similarity score."""

        if min_score is None:
            return None

        if isinstance(min_score, bool) or not isinstance(
            min_score,
            (int, float),
        ):
            raise TypeError("Minimum score must be a numeric value or None.")

        normalized_score = float(min_score)

        if not math.isfinite(normalized_score):
            raise ValueError("Minimum score must be finite.")

        return normalized_score

    @staticmethod
    def _inclusive_score_threshold(min_score: float) -> float:
        """Convert an inclusive domain threshold into a strict Qdrant threshold.

        Qdrant's native score_threshold excludes scores equal to the supplied
        threshold. PlugRAG, however, must retain scores equal to min_score.

        Qdrant cosine scores use float32 precision. We therefore find the
        greatest float32 value strictly below min_score.

        Qdrant's strict comparison:
            score > preceding_float32

        is then equivalent, for float32 scores, to:
            score >= min_score

        A final local comparison is still performed in search().

        This helper is intended for thresholds in the interval (-1.0, 1.0].
        Values outside that interval are handled separately by search().
        """

        if not -1.0 < min_score <= 1.0:
            raise ValueError(
                "Inclusive threshold conversion requires a score in (-1.0, 1.0]."
            )

        # Round the requested Python float to the nearest IEEE-754 float32.
        rounded = struct.unpack(
            "!f",
            struct.pack("!f", min_score),
        )[0]

        # If rounding moved below the requested threshold, this rounded value
        # is already the greatest float32 value strictly below min_score.
        if rounded < min_score:
            return rounded

        # Otherwise, the rounded float32 value is equal to or above the
        # requested threshold. We need its immediately preceding float32 value.
        bits = struct.unpack(
            "!I",
            struct.pack("!f", rounded),
        )[0]

        # Positive float32 bit patterns increase with numeric value.
        # Negative float32 bit patterns decrease with numeric value.
        # Increasing the bit pattern moves to the preceding number.
        if rounded > 0.0:
            bits -= 1
        elif rounded < 0.0:
            bits += 1
        else:
            # The predecessor of either signed zero is the smallest
            # negative float32 subnormal value.
            bits = 0x80000001

        return struct.unpack(
            "!f",
            struct.pack("!I", bits),
        )[0]

    def _validate_embedded_chunk(
        self,
        embedded_chunk: EmbeddedChunk,
    ) -> None:
        """Validate compatibility with this collection."""

        if not isinstance(embedded_chunk, EmbeddedChunk):
            raise TypeError("Expected an EmbeddedChunk instance.")

        if embedded_chunk.dimensions != self._vector_size:
            raise ValueError(
                f"Chunk {embedded_chunk.chunk_id!r} has "
                f"{embedded_chunk.dimensions} dimensions; "
                f"expected {self._vector_size}."
            )

        if embedded_chunk.model_name != self._model_name:
            raise ValueError(
                f"Chunk {embedded_chunk.chunk_id!r} was embedded with "
                f"{embedded_chunk.model_name!r}; "
                f"expected {self._model_name!r}."
            )

        if not any(value != 0.0 for value in embedded_chunk.vector):
            raise ValueError(
                f"Chunk {embedded_chunk.chunk_id!r} has a zero vector."
            )

        # Qdrant payloads must contain JSON-compatible values.
        try:
            json.dumps(embedded_chunk.chunk.metadata, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Chunk {embedded_chunk.chunk_id!r} metadata "
                "must contain JSON-compatible values."
            ) from error

    def _to_point(self, embedded_chunk: EmbeddedChunk) -> models.PointStruct:
        """Serialize an embedded chunk into a Qdrant point."""

        chunk = embedded_chunk.chunk

        payload = {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "source": chunk.source,
            "content": chunk.content,
            "chunk_index": chunk.chunk_index,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "metadata": json.loads(
                json.dumps(chunk.metadata, allow_nan=False)
            ),
            "model_name": embedded_chunk.model_name,
        }

        return models.PointStruct(
            id=self._point_id(chunk.chunk_id),
            vector=list(embedded_chunk.vector),
            payload=payload,
        )

    @staticmethod
    def _from_record(
        record: models.Record | models.ScoredPoint,
    ) -> EmbeddedChunk:
        """Reconstruct an EmbeddedChunk from a Qdrant record."""

        payload = record.payload

        if not isinstance(payload, dict):
            raise TypeError("Qdrant record payload must be a dictionary.")

        required_fields = {
            "chunk_id",
            "document_id",
            "source",
            "content",
            "chunk_index",
            "start_char",
            "end_char",
            "metadata",
            "model_name",
        }

        missing_fields = required_fields.difference(payload)

        if missing_fields:
            raise ValueError(
                "Qdrant record is missing payload fields: "
                f"{sorted(missing_fields)}."
            )

        if not isinstance(payload["metadata"], dict):
            raise TypeError("Stored chunk metadata must be a dictionary.")

        vector = record.vector

        if not isinstance(vector, list):
            raise TypeError("Qdrant record must contain a dense vector.")

        chunk = Chunk(
            chunk_id=payload["chunk_id"],
            document_id=payload["document_id"],
            source=payload["source"],
            content=payload["content"],
            chunk_index=payload["chunk_index"],
            start_char=payload["start_char"],
            end_char=payload["end_char"],
            metadata=payload["metadata"],
        )

        return EmbeddedChunk(
            chunk=chunk,
            vector=tuple(vector),
            model_name=payload["model_name"],
        )

    def upsert(self, embedded_chunk: EmbeddedChunk) -> None:
        """Insert or replace one embedded chunk."""

        self.upsert_many([embedded_chunk])

    def upsert_many(
        self,
        embedded_chunks: Sequence[EmbeddedChunk],
    ) -> None:
        """Insert or replace multiple embedded chunks.

        All inputs are validated before the Qdrant write is submitted.
        Duplicate chunk IDs in one batch are rejected to avoid ambiguous
        overwrite ordering.
        """

        if not isinstance(embedded_chunks, (list, tuple)):
            raise TypeError("Embedded chunks must be supplied as a list or tuple.")

        if not embedded_chunks:
            return

        seen_ids: set[str] = set()

        for embedded_chunk in embedded_chunks:
            self._validate_embedded_chunk(embedded_chunk)

            if embedded_chunk.chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate chunk ID in batch: {embedded_chunk.chunk_id!r}."
                )

            seen_ids.add(embedded_chunk.chunk_id)

        points = [
            self._to_point(embedded_chunk)
            for embedded_chunk in embedded_chunks
        ]

        self._client.upsert(
            collection_name=self._collection_name,
            points=points,
            wait=True,
        )

    def get(self, chunk_id: str) -> EmbeddedChunk | None:
        """Retrieve an embedded chunk by its original application ID."""

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("Chunk ID cannot be empty.")

        records = self._client.retrieve(
            collection_name=self._collection_name,
            ids=[self._point_id(chunk_id)],
            with_payload=True,
            with_vectors=True,
        )

        if not records:
            return None

        return self._from_record(records[0])

    def delete(self, chunk_id: str) -> bool:
        """Delete a chunk and report whether it existed."""

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("Chunk ID cannot be empty.")

        point_id = self._point_id(chunk_id)

        records = self._client.retrieve(
            collection_name=self._collection_name,
            ids=[point_id],
            with_payload=False,
            with_vectors=False,
        )

        if not records:
            return False

        self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.PointIdsList(points=[point_id]),
            wait=True,
        )

        return True

    def delete_by_document_id(self, document_id: str) -> None:
        """Delete every stored chunk belonging to one document.

        Qdrant performs this operation using a native payload filter.
        It does not retrieve every point or require application-side
        iteration over the collection.

        The document ID is matched exactly against the document_id
        payload field stored with each chunk.

        Deleting an unknown document ID is a no-op.

        Args:
            document_id:
                Stable identifier of the document whose chunks should
                be deleted.

        Raises:
            TypeError:
                If document_id is not a string.
            ValueError:
                If document_id is empty or contains only whitespace.

        Recognized Qdrant API and SQLite operational failures are
        translated by _OperationalQdrantClient into VectorStoreError.
        """

        self._validate_document_id(document_id)

        self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def delete_by_source_path(self, source_path: str) -> None:
        """Delete every stored chunk originating from one source file.

        Qdrant performs this operation using a native nested payload filter.
        It does not retrieve every point or require application-side
        iteration over the collection.

        The source path is matched exactly against:

            metadata.ingestion.source_path

        This removes chunks from every extracted document produced
        from the same uploaded file.

        Deleting an unknown source path is a no-op.

        Args:
            source_path:
                Exact stored source path associated with the uploaded file.

        Raises:
            TypeError:
                If source_path is not a string.
            ValueError:
                If source_path is empty or contains only whitespace.

        Recognized Qdrant API and SQLite operational failures are
        translated by _OperationalQdrantClient into VectorStoreError.
        """

        self._validate_source_path(source_path)

        self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="metadata.ingestion.source_path",
                            match=models.MatchValue(value=source_path),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def search(
        self,
        query_vector: Sequence[float],
        limit: int = 5,
        filters: VectorSearchFilter | None = None,
        min_score: float | None = None,
    ) -> tuple[VectorSearchResult, ...]:
        """Return nearest chunks satisfying optional retrieval constraints.

        Payload filters are evaluated by Qdrant.

        Qdrant applies the requested top-k directly. When min_score is
        supplied, a relaxed native threshold preserves PlugRAG's inclusive
        score boundary while still allowing Qdrant to perform top-k selection.

        The exact inclusive comparison is applied locally as a defensive check.
        """

        if not isinstance(query_vector, (list, tuple)):
            raise TypeError("Query vector must be a list or tuple.")

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("Search limit must be an integer.")

        if limit <= 0:
            raise ValueError("Search limit must be greater than zero.")

        if filters is not None and not isinstance(filters, VectorSearchFilter):
            raise TypeError("Filters must be a VectorSearchFilter instance or None.")

        normalized_min_score = self._validate_min_score(min_score)

        if len(query_vector) != self._vector_size:
            raise ValueError(
                f"Query vector has {len(query_vector)} dimensions; "
                f"expected {self._vector_size}."
            )

        normalized_vector: list[float] = []

        for index, value in enumerate(query_vector):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"Query vector value at index {index} must be numeric."
                )

            numeric_value = float(value)

            if not math.isfinite(numeric_value):
                raise ValueError(
                    f"Query vector value at index {index} must be finite."
                )

            normalized_vector.append(numeric_value)

        if not any(value != 0.0 for value in normalized_vector):
            raise ValueError("Query vector cannot be a zero vector.")

        # Cosine similarity is bounded by [-1.0, 1.0].
        # No result can satisfy a threshold greater than 1.0.
        if normalized_min_score is not None and normalized_min_score > 1.0:
            return ()

        query_filter = self._build_query_filter(filters)

        if normalized_min_score is None or normalized_min_score <= -1.0:
            # At or below -1.0, every valid cosine score qualifies. No native
            # threshold is necessary, so Qdrant can simply return the requested
            # top-k.
            score_threshold = None
        else:
            # Qdrant applies the native threshold before top-k selection.
            # For thresholds in (-1, 1], convert the inclusive PlugRAG boundary
            # into an equivalent strict float32 boundary.
            score_threshold = self._inclusive_score_threshold(
                normalized_min_score
            )

        response = self._client.query_points(
            collection_name=self._collection_name,
            query=normalized_vector,
            query_filter=query_filter,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=True,
        )

        results: list[VectorSearchResult] = []

        for point in response.points:
            score = float(point.score)

            # Preserve the exact inclusive domain contract locally.
            if (
                normalized_min_score is not None
                and score < normalized_min_score
            ):
                continue

            embedded_chunk = self._from_record(point)

            results.append(
                VectorSearchResult(
                    embedded_chunk=embedded_chunk,
                    score=score,
                )
            )

            # Qdrant returns points in descending similarity order.
            # The native threshold has already been applied before top-k.
            if len(results) == limit:
                break

        return tuple(results)

    @property
    def count(self) -> int:
        """Return the exact number of stored chunks."""

        result = self._client.count(
            collection_name=self._collection_name,
            exact=True,
        )
        return result.count

    def clear(self) -> None:
        """Delete all points while keeping the collection configuration."""

        point_ids = []
        offset = None

        while True:
            records, next_offset = self._client.scroll(
                collection_name=self._collection_name,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )

            point_ids.extend(record.id for record in records)

            if next_offset is None:
                break

            offset = next_offset

        if point_ids:
            self._client.delete(
                collection_name=self._collection_name,
                points_selector=models.PointIdsList(points=point_ids),
                wait=True,
            )

    def close(self) -> None:
        """Close the underlying client only when this adapter created it.

        Injected clients remain the responsibility of their creator.
        """

        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        """Return this adapter as a context manager resource."""

        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Release an internally owned client when leaving the context."""

        self.close()
