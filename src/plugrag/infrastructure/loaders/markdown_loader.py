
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
    create_document,
    validate_source_file,
)


class MarkdownLoader:
    """Load Markdown documents while preserving their structure."""

    SUPPORTED_EXTENSIONS = (".md", ".markdown")

    def load(self, file_path: Path) -> list[Document]:
        """Extract Markdown source as a normalized Document."""

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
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
