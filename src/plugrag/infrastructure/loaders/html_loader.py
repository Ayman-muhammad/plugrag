"""
HTML document loader.

Extracts readable page text while removing elements that normally
contain executable code, styling, or non-content implementation details.
"""

from pathlib import Path

from bs4 import BeautifulSoup

from plugrag.domain.models import Document
from plugrag.infrastructure.loaders._utils import (
    DEFAULT_MAX_TEXT_FILE_SIZE_BYTES,
    create_document,
    validate_file_size,
    validate_positive_limit,
    validate_source_file,
)

DEFAULT_MAX_FILE_SIZE_BYTES = DEFAULT_MAX_TEXT_FILE_SIZE_BYTES


class HTMLLoader:
    """Extract readable text and metadata from HTML documents."""

    SUPPORTED_EXTENSIONS = (".html", ".htm")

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
        """Parse HTML and return one normalized Document."""

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        validate_file_size(
            path,
            max_file_size_bytes=self.max_file_size_bytes,
            format_name="HTML",
        )

        try:
            html_content = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Unable to decode HTML file '{path.name}' as UTF-8."
            ) from exc
        except OSError as exc:
            raise ValueError(
                f"Unable to read HTML file '{path.name}'."
            ) from exc

        soup = BeautifulSoup(html_content, "html.parser")

        # These elements are not useful as ordinary document text.
        for element in soup(
            ["script", "style", "noscript", "template"]
        ):
            element.decompose()

        title_tag = soup.find("title")
        title = (
            title_tag.get_text(strip=True)
            if title_tag
            else None
        )

        # Keep paragraph and heading boundaries readable.
        content = soup.get_text(
            separator="\n",
            strip=True,
        )

        metadata = {}

        if title:
            metadata["title"] = title

        document = create_document(
            file_path=path,
            content=content,
            format_name="html",
            metadata=metadata,
        )

        return [document]
