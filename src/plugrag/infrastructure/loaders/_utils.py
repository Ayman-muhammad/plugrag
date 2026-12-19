
"""
Shared utilities for document loader implementations.

This module centralizes common file validation and Document creation
so individual loaders can focus on format-specific extraction.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from plugrag.domain.models import Document


def validate_source_file(
    file_path: Path,
    supported_extensions: tuple[str, ...],
) -> Path:
    """
    Validate that the supplied path identifies a supported regular file.

    Args:
        file_path: Path to the source document.
        supported_extensions: Accepted extensions, including periods.

    Returns:
        A normalized Path object.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the path is not a regular file or has an
            unsupported extension.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document does not exist: {path.name}")

    if not path.is_file():
        raise ValueError(f"Expected a regular file, received: {path.name}")

    extension = path.suffix.lower()

    if extension not in supported_extensions:
        supported = ", ".join(supported_extensions)

        raise ValueError(
            f"Unsupported extension '{extension}' for {path.name}. "
            f"Supported extensions: {supported}"
        )

    return path


def create_document(
    file_path: Path,
    content: str,
    format_name: str,
    metadata: dict | None = None,
) -> Document:
    """
    Construct a normalized domain Document.

    Document identifiers are deterministic for a given resolved source
    path. This makes repeated ingestion of the same file addressable
    using the same identifier.

    Note:
        A future ingestion layer will additionally use content hashes
        to detect modified documents and duplicate content.
    """

    if not content or not content.strip():
        raise ValueError(
            f"No extractable text found in document: {file_path.name}"
        )

    resolved_path = str(file_path.resolve())

    path_hash = hashlib.sha256(
        resolved_path.encode("utf-8")
    ).hexdigest()[:12]

    document_id = f"{file_path.stem}_{path_hash}"

    document_metadata = {
        "file_name": file_path.name,
        "file_extension": file_path.suffix.lower(),
        "format": format_name,
    }

    if metadata:
        document_metadata.update(metadata)

    return Document(
        document_id=document_id,
        content=content.strip(),
        source=file_path.name,
        metadata=document_metadata,
    )
