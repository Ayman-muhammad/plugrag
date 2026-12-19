
"""
Plain text document loader.

Supports UTF-8 text files, including files containing a UTF-8 BOM.
Text decoding is deliberately strict: corrupted or unsupported encodings
must not silently produce misleading document content.
"""

from pathlib import Path

from plugrag.domain.models import Document
from plugrag.infrastructure.loaders._utils import (
    create_document,
    validate_source_file,
)


class TextFileLoader:
    """Extract normalized text from .txt files."""

    SUPPORTED_EXTENSIONS = (".txt",)

    def load(self, file_path: Path) -> list[Document]:
        """
        Load a plain text file.

        Returns:
            A list containing one normalized Document.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is invalid, empty, or unreadable
                as UTF-8.
        """

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        try:
            content = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Unable to decode '{path.name}' as UTF-8."
            ) from exc
        except OSError as exc:
            raise ValueError(
                f"Unable to read text file '{path.name}'."
            ) from exc

        document = create_document(
            file_path=path,
            content=content,
            format_name="txt",
        )

        return [document]
