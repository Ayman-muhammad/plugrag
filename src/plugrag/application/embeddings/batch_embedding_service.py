
"""
Batch embedding application service.

Coordinates the conversion of document chunks into embedding vectors.

Responsibilities:
    - Validate incoming chunks.
    - Invoke the configured embedding provider in a single batch.
    - Verify provider output count and structure.
    - Validate each generated vector.
    - Associate vectors with their original chunks.
    - Preserve per-chunk outcomes.
    - Produce an aggregate batch result.

This service depends on the domain TextEmbedder abstraction rather
than a concrete infrastructure implementation.
"""

from collections.abc import Sequence
from math import isfinite
from time import perf_counter

from plugrag.application.embeddings.embedding_result import (
    BatchEmbeddingResult,
    BatchEmbeddingStatus,
    ChunkEmbeddingResult,
    EmbeddingStatus,
)
from plugrag.domain.interfaces import TextEmbedder
from plugrag.domain.models import Chunk, EmbeddedChunk


class BatchEmbeddingService:
    """
    Application service for batch chunk embedding.

    Args:
        embedder: An implementation of the TextEmbedder contract.
        model_name: Exact model identifier used by the provider.

    The model name is supplied explicitly instead of being inferred
    from an infrastructure implementation. This keeps the application
    service independent of provider-specific attributes.
    """

    def __init__(
        self,
        embedder: TextEmbedder,
        model_name: str,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Embedding model name cannot be empty.")

        self._embedder = embedder
        self._model_name = model_name.strip()

    def embed_chunks(
        self,
        chunks: Sequence[Chunk],
    ) -> BatchEmbeddingResult:
        """
        Generate embeddings for a collection of chunks.

        Empty input is reported as SKIPPED.

        The provider is called once for the entire batch. If the provider
        fails or returns an incorrect number of vectors, every chunk in
        the batch is marked as failed because safe positional association
        cannot be guaranteed.

        If the output count is correct, malformed individual vectors are
        isolated and reported as per-chunk failures.

        Args:
            chunks: Ordered collection of source chunks.

        Returns:
            Aggregate result containing successful embeddings and
            individual failure information.
        """
        started_at = perf_counter()

        validated_chunks = self._validate_chunks(chunks)

        if not validated_chunks:
            return BatchEmbeddingResult(
                status=BatchEmbeddingStatus.SKIPPED,
                results=(),
                model_name=self._model_name,
                dimensions=None,
                duration_seconds=perf_counter() - started_at,
            )

        texts = [chunk.content for chunk in validated_chunks]

        try:
            vectors = self._embedder.embed(texts)
        except Exception as error:  # noqa: BLE001
            # Intentional application-boundary isolation:
            # a provider failure becomes a failed batch result rather
            # than terminating the surrounding document pipeline.
            return self._build_failed_batch(
                chunks=validated_chunks,
                error=error,
                started_at=started_at,
            )

        if not isinstance(vectors, (list, tuple)):
            return self._build_failed_batch(
                chunks=validated_chunks,
                error=TypeError(
                    "Embedding provider must return a list or tuple of vectors."
                ),
                started_at=started_at,
            )

        if len(vectors) != len(validated_chunks):
            return self._build_failed_batch(
                chunks=validated_chunks,
                error=ValueError(
                    "Embedding provider returned "
                    f"{len(vectors)} vectors for "
                    f"{len(validated_chunks)} chunks."
                ),
                started_at=started_at,
            )

        results: list[ChunkEmbeddingResult] = []
        expected_dimensions: int | None = None

        for chunk, vector in zip(validated_chunks, vectors):
            try:
                embedded_chunk = self._create_embedded_chunk(
                    chunk=chunk,
                    vector=vector,
                    expected_dimensions=expected_dimensions,
                )

                if expected_dimensions is None:
                    expected_dimensions = embedded_chunk.dimensions

                results.append(
                    ChunkEmbeddingResult(
                        chunk_id=chunk.chunk_id,
                        status=EmbeddingStatus.SUCCESS,
                        embedded_chunk=embedded_chunk,
                    )
                )

            except (TypeError, ValueError) as error:
                results.append(
                    ChunkEmbeddingResult(
                        chunk_id=chunk.chunk_id,
                        status=EmbeddingStatus.FAILED,
                        error_type=type(error).__name__,
                        error_message=str(error),
                    )
                )

        successful_count = sum(result.is_successful for result in results)
        failed_count = len(results) - successful_count

        if failed_count == 0:
            batch_status = BatchEmbeddingStatus.SUCCESS
        elif successful_count > 0:
            batch_status = BatchEmbeddingStatus.PARTIAL_SUCCESS
        else:
            batch_status = BatchEmbeddingStatus.FAILED

        return BatchEmbeddingResult(
            status=batch_status,
            results=tuple(results),
            model_name=self._model_name,
            dimensions=expected_dimensions,
            duration_seconds=perf_counter() - started_at,
        )

    @staticmethod
    def _validate_chunks(chunks: Sequence[Chunk]) -> tuple[Chunk, ...]:
        """
        Validate the complete input before invoking the provider.

        Duplicate chunk identifiers are rejected because they would make
        downstream provenance and result association ambiguous.
        """
        if not isinstance(chunks, (list, tuple)):
            raise TypeError("Chunks must be supplied as a list or tuple.")

        validated = tuple(chunks)

        seen_ids: set[str] = set()

        for index, chunk in enumerate(validated):
            if not isinstance(chunk, Chunk):
                raise TypeError(
                    f"Item at index {index} must be a Chunk instance."
                )

            if chunk.chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate chunk ID encountered: {chunk.chunk_id!r}."
                )

            seen_ids.add(chunk.chunk_id)

        return validated

    def _create_embedded_chunk(
        self,
        chunk: Chunk,
        vector: object,
        expected_dimensions: int | None,
    ) -> EmbeddedChunk:
        """Validate one vector and associate it with its source chunk."""

        if not isinstance(vector, (list, tuple)):
            raise TypeError("Embedding provider returned a non-sequence vector.")

        if not vector:
            raise ValueError("Embedding provider returned an empty vector.")

        normalized_vector: list[float] = []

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

            normalized_vector.append(numeric_value)

        if (
            expected_dimensions is not None
            and len(normalized_vector) != expected_dimensions
        ):
            raise ValueError(
                "Inconsistent embedding dimensions: expected "
                f"{expected_dimensions}, received {len(normalized_vector)}."
            )

        return EmbeddedChunk(
            chunk=chunk,
            vector=tuple(normalized_vector),
            model_name=self._model_name,
        )

    def _build_failed_batch(
        self,
        chunks: tuple[Chunk, ...],
        error: Exception,
        started_at: float,
    ) -> BatchEmbeddingResult:
        """Create a failed result when safe batch association is impossible."""

        results = tuple(
            ChunkEmbeddingResult(
                chunk_id=chunk.chunk_id,
                status=EmbeddingStatus.FAILED,
                error_type=type(error).__name__,
                error_message=str(error),
            )
            for chunk in chunks
        )

        return BatchEmbeddingResult(
            status=BatchEmbeddingStatus.FAILED,
            results=results,
            model_name=self._model_name,
            dimensions=None,
            duration_seconds=perf_counter() - started_at,
        )
