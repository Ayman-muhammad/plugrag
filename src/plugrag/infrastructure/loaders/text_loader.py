"""
Plain text document loader.

Supports UTF-8 text files, including files containing a UTF-8 BOM.
Text decoding is deliberately strict: corrupted or unsupported encodings
must not silently produce misleading document content.
"""

from pathlib import Path

from plugrag.domain.models import Document
from plugrag.infrastructure.loaders._utils import (
    DEFAULT_MAX_TEXT_FILE_SIZE_BYTES,
    create_document,
    validate_file_size,
    validate_positive_limit,
    validate_source_file,
)

DEFAULT_MAX_FILE_SIZE_BYTES = DEFAULT_MAX_TEXT_FILE_SIZE_BYTES


class TextFileLoader:
    """Extract normalized text from .txt files."""

    SUPPORTED_EXTENSIONS = (".txt",)

    def __init__(
        self,
        *,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> None:
        validate_positive_limit(
            max_file_size_bytes,
            name="max_file_size_bytes",
        )
        self.max_file_size_bytes = max_file_size_bytes

    def load(self, file_path: Path) -> list[Document]:
        """Load a plain text file."""

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        validate_file_size(
            path,
            max_file_size_bytes=self.max_file_size_bytes,
            format_name="Text",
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
