
"""
Document loader contract.

This module defines the abstraction that every document loader must
implement, regardless of the file format it supports.

The domain defines the contract. Infrastructure provides implementations.
"""

from pathlib import Path
from typing import Protocol

from plugrag.domain.models import Document


class DocumentLoader(Protocol):
    """
    Structural interface for document loaders.

    Implementations may load one or more Documents from a single file.

    Examples:
        - TXT loader: normally returns one Document.
        - PDF loader: can return one Document per page.
        - DOCX loader: normally returns one Document for the file.

    Returning a list gives every loader a consistent interface and
    allows us to preserve page-level metadata where necessary.
    """

    def load(self, file_path: Path) -> list[Document]:
        """
        Extract content from a file and return normalized Documents.

        Args:
            file_path: Path to the source document.

        Returns:
            A list of normalized Document objects.

        Raises:
            FileNotFoundError: If the source file does not exist.
            ValueError: If the document cannot be processed.
        """
        ...
