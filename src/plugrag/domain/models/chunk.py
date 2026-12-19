from dataclasses import dataclass, field


@dataclass
class Chunk:
    """
    Represents a smaller section extracted from a document.
    """

    chunk_id: str
    document_id: str
    source: str
    content: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.chunk_id.strip():
            raise ValueError("Chunk ID cannot be empty.")

        if not self.document_id.strip():
            raise ValueError("Document ID cannot be empty.")

        if not self.source.strip():
            raise ValueError("Chunk source cannot be empty.")

        if not self.content.strip():
            raise ValueError("Chunk content cannot be empty.")

        if self.chunk_index < 0:
            raise ValueError("Chunk index cannot be negative.")

        if self.start_char < 0:
            raise ValueError("Start position cannot be negative.")

        if self.end_char <= self.start_char:
            raise ValueError("End position must be greater than start position.")