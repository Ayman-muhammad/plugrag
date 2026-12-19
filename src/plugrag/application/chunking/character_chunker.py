
from plugrag.domain.models import Chunk, Document


class CharacterChunker:
    """
    Splits document content into overlapping character-based chunks.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("Chunk size must be greater than zero.")

        if chunk_overlap < 0:
            raise ValueError("Chunk overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, document: Document) -> list[Chunk]:
        """
        Split a document into overlapping chunks.

        Each chunk retains its source document identity,
        metadata, and original character positions.
        """

        content = document.content
        chunks: list[Chunk] = []

        if not content:
            return chunks

        step = self.chunk_size - self.chunk_overlap

        start = 0
        chunk_index = 0

        while start < len(content):
            end = min(start + self.chunk_size, len(content))

            chunk_content = content[start:end]

            chunk = Chunk(
                chunk_id=f"{document.document_id}_chunk_{chunk_index}",
                document_id=document.document_id,
                source=document.source,
                content=chunk_content,
                chunk_index=chunk_index,
                start_char=start,
                end_char=end,
                metadata=document.metadata.copy(),
            )

            chunks.append(chunk)

            # Stop when the current chunk reaches the document end.
            if end == len(content):
                break

            start += step
            chunk_index += 1

        return chunks
