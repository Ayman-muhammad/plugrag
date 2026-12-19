
"""
XML document loader.

Uses Python's standard XML parser to extract textual values from
well-formed XML documents.

Malformed XML is rejected instead of being silently accepted.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

from plugrag.domain.models import Document
from plugrag.infrastructure.loaders._utils import (
    create_document,
    validate_source_file,
)


class XMLLoader:
    """Extract textual content from XML documents."""

    SUPPORTED_EXTENSIONS = (".xml",)

    def load(self, file_path: Path) -> list[Document]:
        """Parse XML and return one normalized Document."""

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        try:
            tree = ET.parse(path)
        except ET.ParseError as exc:
            raise ValueError(
                f"Malformed XML document: '{path.name}'."
            ) from exc
        except OSError as exc:
            raise ValueError(
                f"Unable to read XML file '{path.name}'."
            ) from exc

        root = tree.getroot()

        # Extract textual values while preserving their document order.
        text_values = [
            value.strip()
            for value in root.itertext()
            if value and value.strip()
        ]

        content = "\n".join(text_values)

        document = create_document(
            file_path=path,
            content=content,
            format_name="xml",
            metadata={
                "root_element": root.tag,
            },
        )

        return [document]
