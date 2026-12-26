"""
Microsoft PowerPoint PPTX document loader.

Extracts text from PowerPoint slides, text boxes, grouped shapes,
and tables.

Each non-empty slide becomes an independent domain Document.
Slide metadata preserves the original slide position and title.
"""

from __future__ import annotations

from pathlib import Path
from zipfile import BadZipFile

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.shapes.base import BaseShape
from pptx.slide import Slide
from pptx.table import Table as PowerPointTable

from plugrag.domain.models import Document
from plugrag.infrastructure.loaders._utils import (
    create_document,
    validate_source_file,
    validate_zip_archive,
)


class PPTXLoader:
    """Extract slide-level text from PowerPoint presentations."""

    SUPPORTED_EXTENSIONS = (".pptx",)

    def load(self, file_path: Path) -> list[Document]:
        """
        Extract readable text from a PowerPoint presentation.

        Each non-empty slide produces one Document.

        Args:
            file_path: Path to the PPTX presentation.

        Returns:
            A list of slide-level Documents.

        Raises:
            FileNotFoundError: If the presentation does not exist.
            ValueError: If the presentation is invalid, unreadable,
                or contains no extractable text.
        """

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        try:
            validate_zip_archive(path)
        except BadZipFile as exc:
            raise ValueError(
                f"Unable to read PPTX presentation '{path.name}'. "
                "The file may be corrupted, encrypted, or invalid."
            ) from exc

        try:
            presentation = Presentation(str(path))
        except Exception as exc:
            raise ValueError(
                f"Unable to read PPTX presentation '{path.name}'. "
                "The file may be corrupted, encrypted, or invalid."
            ) from exc

        total_slides = len(presentation.slides)
        documents: list[Document] = []

        for slide_index, slide in enumerate(presentation.slides):
            slide_number = slide_index + 1
            slide_title = self._extract_slide_title(slide)

            extracted_blocks: list[str] = []

            for shape in slide.shapes:
                extracted_blocks.extend(
                    self._extract_shape_content(shape)
                )

            content = "\n\n".join(
                block for block in extracted_blocks if block.strip()
            )

            if not content.strip():
                continue

            document = create_document(
                file_path=path,
                content=content,
                format_name="pptx",
                metadata={
                    "slide_number": slide_number,
                    "total_slides": total_slides,
                    "slide_title": slide_title,
                    "slide_layout": slide.slide_layout.name,
                },
            )

            document.document_id = (
                f"{document.document_id}_slide_{slide_number}"
            )

            documents.append(document)

        if not documents:
            raise ValueError(
                f"No extractable text found in PPTX presentation: {path.name}"
            )

        return documents

    @staticmethod
    def _extract_slide_title(slide: Slide) -> str:
        """
        Extract the slide title.

        First, use PowerPoint's semantic title placeholder. If the slide
        has no title placeholder, fall back to its first non-empty text
        shape. This supports presentations using custom layouts.
        """

        title_shape = slide.shapes.title

        if title_shape is not None and title_shape.text.strip():
            return title_shape.text.strip()

        for shape in slide.shapes:
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                continue

            if shape.has_text_frame and shape.text.strip():
                return shape.text.strip().splitlines()[0]

        return ""

    @classmethod
    def _extract_shape_content(cls, shape: BaseShape) -> list[str]:
        """Extract text recursively from a PowerPoint shape."""

        blocks: list[str] = []

        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            for child_shape in shape.shapes:
                blocks.extend(cls._extract_shape_content(child_shape))

            return blocks

        if shape.has_text_frame:
            text = "\n".join(
                paragraph.text.strip()
                for paragraph in shape.text_frame.paragraphs
                if paragraph.text.strip()
            )

            if text:
                blocks.append(text)

        if shape.has_table:
            table_text = cls._format_table(shape.table)

            if table_text:
                blocks.append(table_text)

        return blocks

    @staticmethod
    def _format_table(table: PowerPointTable) -> str:
        """Convert a PowerPoint table into Markdown-compatible text."""

        rows: list[list[str]] = []

        for row in table.rows:
            cells = []

            for cell in row.cells:
                text = "\n".join(
                    paragraph.text.strip()
                    for paragraph in cell.text_frame.paragraphs
                    if paragraph.text.strip()
                )

                text = text.replace("|", r"\|")
                text = text.replace("\n", "<br>")

                cells.append(text)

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
