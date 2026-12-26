"""
PDF document loader.

Extracts text from PDF documents while preserving page-level provenance.

Each PDF page becomes an independent domain Document. This design allows
retrieval results to identify the exact page from which information came.
"""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from plugrag.domain.models import Document
from plugrag.infrastructure.loaders._utils import (
    create_document,
    validate_source_file,
)

DEFAULT_MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024
DEFAULT_MAX_PAGES = 10_000


def _validate_positive_limit(
    value: int,
    *,
    name: str,
) -> None:
    """Validate a positive integer resource limit."""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


class PDFLoader:
    """Extract text from PDF documents, one Document per page."""

    SUPPORTED_EXTENSIONS = (".pdf",)

    def __init__(
        self,
        *,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
        max_pages: int = DEFAULT_MAX_PAGES,
    ) -> None:
        _validate_positive_limit(
            max_file_size_bytes,
            name="max_file_size_bytes",
        )
        _validate_positive_limit(
            max_pages,
            name="max_pages",
        )

        self.max_file_size_bytes = max_file_size_bytes
        self.max_pages = max_pages

    def load(self, file_path: Path) -> list[Document]:
        """
        Extract readable text from a PDF.

        Returns:
            One Document for every page containing extractable text.

        Raises:
            FileNotFoundError: If the PDF does not exist.
            ValueError: If the PDF is invalid, encrypted, unreadable,
                exceeds configured resource limits, or contains no
                extractable text.
        """

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        # Reject oversized files before initializing the PDF parser.
        try:
            file_size = path.stat().st_size
        except OSError as exc:
            raise ValueError(
                f"Unable to read PDF: {path.name}"
            ) from exc

        if file_size > self.max_file_size_bytes:
            raise ValueError(
                f"PDF '{path.name}' exceeds the maximum allowed "
                f"size of {self.max_file_size_bytes} bytes."
            )

        try:
            reader = PdfReader(str(path), strict=True)

            if reader.is_encrypted:
                raise ValueError(
                    f"Encrypted PDF is not supported: {path.name}"
                )

            # Check the page count before extracting any page content.
            total_pages = len(reader.pages)

            if total_pages > self.max_pages:
                raise ValueError(
                    f"PDF '{path.name}' contains {total_pages} pages, "
                    f"exceeding the maximum of {self.max_pages}."
                )

            documents: list[Document] = []

            for page_index, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text()
                except Exception as exc:
                    raise ValueError(
                        f"Unable to extract text from page "
                        f"{page_index + 1} of '{path.name}'."
                    ) from exc

                if not page_text or not page_text.strip():
                    continue

                document = create_document(
                    file_path=path,
                    content=page_text,
                    format_name="pdf",
                    metadata={
                        "page_number": page_index + 1,
                        "total_pages": total_pages,
                    },
                )

                # Make page-level document identifiers unique.
                document.document_id = (
                    f"{document.document_id}_page_{page_index + 1}"
                )

                documents.append(document)

        except ValueError:
            raise
        except PdfReadError as exc:
            raise ValueError(
                f"Invalid or corrupted PDF: {path.name}"
            ) from exc
        except OSError as exc:
            raise ValueError(
                f"Unable to read PDF: {path.name}"
            ) from exc
        except Exception as exc:
            raise ValueError(
                f"Failed to process PDF: {path.name}"
            ) from exc

        if not documents:
            raise ValueError(
                f"No extractable text found in PDF: {path.name}. "
                "The document may be scanned or image-only."
            )

        return documents
