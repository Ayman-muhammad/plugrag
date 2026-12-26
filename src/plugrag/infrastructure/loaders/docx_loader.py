"""
Microsoft Word DOCX document loader.

Extracts paragraphs, headings, and tables from Word documents while
preserving their original order.

One DOCX file produces one domain Document.
"""

from __future__ import annotations

from pathlib import Path
from zipfile import BadZipFile

from docx import Document as WordDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

from plugrag.domain.models import Document
from plugrag.infrastructure.loaders._utils import (
    create_document,
    validate_source_file,
    validate_zip_archive,
)


class DOCXLoader:
    """Extract structured text from Microsoft Word DOCX files."""

    SUPPORTED_EXTENSIONS = (".docx",)

    def load(self, file_path: Path) -> list[Document]:
        """
        Extract readable content from a DOCX document.

        Paragraphs and tables are processed in their original order.
        Heading styles are converted to Markdown headings.

        Args:
            file_path: Path to the DOCX document.

        Returns:
            A list containing one Document.

        Raises:
            FileNotFoundError: If the source file does not exist.
            ValueError: If the document is invalid, unreadable, or empty.
        """

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        try:
            validate_zip_archive(path)
        except BadZipFile as exc:
            raise ValueError(
                f"Unable to read DOCX document '{path.name}'. "
                "The file may be corrupted, encrypted, or invalid."
            ) from exc

        try:
            word_document = WordDocument(str(path))
        except Exception as exc:
            raise ValueError(
                f"Unable to read DOCX document '{path.name}'. "
                "The file may be corrupted, encrypted, or invalid."
            ) from exc

        extracted_blocks: list[str] = []
        paragraph_count = 0
        heading_count = 0
        table_count = 0

        for block in word_document.iter_inner_content():
            if isinstance(block, Paragraph):
                paragraph_text = self._format_paragraph(block)

                if paragraph_text:
                    extracted_blocks.append(paragraph_text)
                    paragraph_count += 1

                    if self._is_heading(block):
                        heading_count += 1

            elif isinstance(block, Table):
                table_text = self._format_table(block)

                if table_text:
                    extracted_blocks.append(table_text)
                    table_count += 1

        content = "\n\n".join(extracted_blocks)

        if not content.strip():
            raise ValueError(
                f"No extractable text found in DOCX document: {path.name}"
            )

        document = create_document(
            file_path=path,
            content=content,
            format_name="docx",
            metadata={
                "paragraph_count": paragraph_count,
                "heading_count": heading_count,
                "table_count": table_count,
            },
        )

        return [document]

    @staticmethod
    def _is_heading(paragraph: Paragraph) -> bool:
        """Check whether a paragraph uses a Word heading style."""

        style_name = paragraph.style.name if paragraph.style else ""

        return style_name.startswith("Heading")

    @classmethod
    def _format_paragraph(cls, paragraph: Paragraph) -> str:
        """Convert a Word paragraph into normalized structured text."""

        text = paragraph.text.strip()

        if not text:
            return ""

        style_name = paragraph.style.name if paragraph.style else ""

        if style_name == "Title":
            return f"# {text}"

        if style_name == "Subtitle":
            return f"## {text}"

        if style_name.startswith("Heading"):
            try:
                level = int(style_name.split()[-1])
            except (ValueError, IndexError):
                level = 1

            level = max(1, min(level, 6))

            return f"{'#' * level} {text}"

        return text

    @staticmethod
    def _format_table(table: Table) -> str:
        """Convert a Word table into Markdown-compatible text."""

        rows: list[list[str]] = []

        for row in table.rows:
            cells = []

            for cell in row.cells:
                cell_text = " / ".join(
                    paragraph.text.strip()
                    for paragraph in cell.paragraphs
                    if paragraph.text.strip()
                )

                cell_text = cell_text.replace("|", r"\|")
                cell_text = cell_text.replace("\n", "<br>")

                cells.append(cell_text)

            if any(cells):
                rows.append(cells)

        if not rows:
            return ""

        column_count = max(len(row) for row in rows)

        normalized_rows = [
            row + [""] * (column_count - len(row))
            for row in rows
        ]

        lines = [
            "| " + " | ".join(normalized_rows[0]) + " |",
            "| " + " | ".join(["---"] * column_count) + " |",
        ]

        lines.extend(
            "| " + " | ".join(row) + " |"
            for row in normalized_rows[1:]
        )

        return "\n".join(lines)
