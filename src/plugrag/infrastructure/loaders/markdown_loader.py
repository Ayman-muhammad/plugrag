"""
Markdown document loader.

Markdown syntax is preserved rather than stripped.

This is intentional: headings, lists, code blocks, tables, and other
Markdown structures can provide useful semantic context to downstream
chunking and retrieval operations.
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


class MarkdownLoader:
    """Load Markdown documents while preserving their structure."""

    SUPPORTED_EXTENSIONS = (".md", ".markdown")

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
        """Extract Markdown source as a normalized Document."""

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        validate_file_size(
            path,
            max_file_size_bytes=self.max_file_size_bytes,
            format_name="Markdown",
        )

        try:
            content = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Unable to decode Markdown file '{path.name}' as UTF-8."
            ) from exc
        except OSError as exc:
            raise ValueError(
                f"Unable to read Markdown file '{path.name}'."
            ) from exc

        document = create_document(
            file_path=path,
            content=content,
            format_name="markdown",
        )

        return [document]
