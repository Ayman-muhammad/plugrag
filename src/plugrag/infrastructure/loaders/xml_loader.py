"""
XML document loader.

Uses Python's standard XML parser to extract textual values from
well-formed XML documents.

Malformed XML is rejected instead of being silently accepted.
File size and element nesting depth are bounded before extraction.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from plugrag.domain.models import Document
from plugrag.infrastructure.loaders._utils import (
    create_document,
    validate_source_file,
)

DEFAULT_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_DEPTH = 128


def _validate_positive_limit(
    value: int,
    *,
    name: str,
) -> None:
    """Validate a positive integer resource limit."""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


class XMLLoader:
    """Extract textual content from XML documents."""

    SUPPORTED_EXTENSIONS = (".xml",)

    def __init__(
        self,
        *,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
        max_depth: int = DEFAULT_MAX_DEPTH,
    ) -> None:
        _validate_positive_limit(
            max_file_size_bytes,
            name="max_file_size_bytes",
        )
        _validate_positive_limit(
            max_depth,
            name="max_depth",
        )

        self.max_file_size_bytes = max_file_size_bytes
        self.max_depth = max_depth

    def load(self, file_path: Path) -> list[Document]:
        """Parse XML and return one normalized Document."""

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        # Reject oversized files before initializing the XML parser.
        try:
            file_size = path.stat().st_size
        except OSError as exc:
            raise ValueError(
                f"Unable to read XML file '{path.name}'."
            ) from exc

        if file_size > self.max_file_size_bytes:
            raise ValueError(
                f"XML file '{path.name}' exceeds the maximum allowed "
                f"size of {self.max_file_size_bytes} bytes."
            )

        root: ET.Element | None = None
        depth = 0

        try:
            # Enforce nesting depth as the parser encounters elements.
            # The file is opened explicitly so its handle is always closed.
            with path.open("rb") as xml_file:
                for event, element in ET.iterparse(
                    xml_file,
                    events=("start", "end"),
                ):
                    if event == "start":
                        depth += 1

                        if depth > self.max_depth:
                            raise ValueError(
                                f"XML file '{path.name}' exceeds the "
                                f"maximum nesting depth of "
                                f"{self.max_depth}."
                            )

                        if root is None:
                            root = element
                    else:
                        depth -= 1

        except ET.ParseError as exc:
            raise ValueError(
                f"Malformed XML document: '{path.name}'."
            ) from exc
        except OSError as exc:
            raise ValueError(
                f"Unable to read XML file '{path.name}'."
            ) from exc

        if root is None:
            raise ValueError(
                f"Malformed XML document: '{path.name}'."
            )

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
