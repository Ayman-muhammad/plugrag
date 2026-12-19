
"""
Batch document chunking service.

This application service coordinates the chunking of multiple
documents through an injected document chunker.

Responsibilities:
    1. Validate the incoming document collection.
    2. Delegate each document to the configured chunker.
    3. Validate the chunker's output.
    4. Isolate individual document failures.
    5. Aggregate chunks and document-level outcomes.

The service does not implement chunk-splitting algorithms.
Those remain the responsibility of the configured chunker.
"""

from typing import Protocol

from plugrag.application.chunking.character_chunker import CharacterChunker
from plugrag.application.chunking.chunking_result import (
    BatchChunkingResult,
    ChunkingStatus,
    DocumentChunkingResult,
)
from plugrag.domain.models import Chunk, Document


class _DocumentChunker(Protocol):
    """Contract required by the batch chunking orchestrator."""

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split one document into chunks."""
        ...


class BatchChunker:
    """
    Coordinate chunking across multiple documents.

    Args:
        chunker:
            Component responsible for splitting an individual document.
            CharacterChunker is used when no chunker is supplied.

    Failure isolation:
        An exception raised while processing one document is recorded
        in its result. Processing then continues with the next document.

    Input validation:
        The complete input collection is validated before processing
        begins. Invalid collection members raise TypeError rather than
        producing an incomplete batch report.
    """

    def __init__(
        self,
        chunker: _DocumentChunker | None = None,
    ) -> None:
        self.chunker = chunker or CharacterChunker()

    def chunk_documents(
        self,
        documents: tuple[Document, ...] | list[Document],
    ) -> BatchChunkingResult:
        """
        Chunk a collection of documents.

        Returns:
            BatchChunkingResult containing individual outcomes and
            all successfully created chunks.

        Raises:
            TypeError: If the input is not a list or tuple of Documents.
        """
        if not isinstance(documents, (list, tuple)):
            raise TypeError("Documents must be supplied as a list or tuple.")

        # Validate the complete collection before doing any work.
        for index, document in enumerate(documents):
            if not isinstance(document, Document):
                raise TypeError(
                    f"Invalid item at index {index}: "
                    "every item must be a Document instance."
                )

        results: list[DocumentChunkingResult] = []

        for document in documents:
            result = self._chunk_document(document)
            results.append(result)

        return BatchChunkingResult(
            documents=tuple(results),
        )

    def _chunk_document(
        self,
        document: Document,
    ) -> DocumentChunkingResult:
        """
        Process one document and capture its individual outcome.

        A document that produces no chunks is marked as skipped.
        Unexpected errors are recorded without stopping the batch.
        """
        try:
            chunks = self.chunker.chunk_document(document)

            if not isinstance(chunks, list):
                raise TypeError(
                    "Document chunker must return a list of Chunk objects."
                )

            if not all(isinstance(chunk, Chunk) for chunk in chunks):
                raise TypeError(
                    "Document chunker returned an invalid item. "
                    "Every item must be a Chunk instance."
                )

            if not chunks:
                return DocumentChunkingResult(
                    document_id=document.document_id,
                    source=document.source,
                    status=ChunkingStatus.SKIPPED,
                    reason="The document produced no chunks.",
                )

            return DocumentChunkingResult(
                document_id=document.document_id,
                source=document.source,
                status=ChunkingStatus.SUCCESS,
                chunks=tuple(chunks),
            )

        except Exception as error:  # noqa: BLE001
            # Intentional per-document isolation boundary.
            # Different chunking implementations may raise different
            # exception types. BaseException subclasses are not caught.
            return DocumentChunkingResult(
                document_id=document.document_id,
                source=document.source,
                status=ChunkingStatus.FAILED,
                error_type=type(error).__name__,
                error_message=str(error),
            )
