from dataclasses import dataclass, field


@dataclass
class Document:
    """
    Represents an original document after text extraction.
    """

    document_id: str
    content: str
    source: str
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.document_id.strip():
            raise ValueError("Document ID cannot be empty.")

        if not self.content.strip():
            raise ValueError("Document content cannot be empty.")

        if not self.source.strip():
            raise ValueError("Document source cannot be empty.")