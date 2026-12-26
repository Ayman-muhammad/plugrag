"""
Shared utilities for document loader implementations.

This module centralizes common file validation, resource-limit validation,
ZIP archive safety checks, and Document creation so individual loaders
can focus on format-specific extraction.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from zipfile import ZipFile

from plugrag.domain.models import Document

DEFAULT_MAX_TEXT_FILE_SIZE_BYTES = 50 * 1024 * 1024

DEFAULT_MAX_ARCHIVE_SIZE_BYTES = 100 * 1024 * 1024
DEFAULT_MAX_ARCHIVE_ENTRIES = 10_000
DEFAULT_MAX_UNCOMPRESSED_SIZE_BYTES = 500 * 1024 * 1024
DEFAULT_MAX_ARCHIVE_ENTRY_SIZE_BYTES = 100 * 1024 * 1024
DEFAULT_MAX_COMPRESSION_RATIO = 200.0


def validate_positive_limit(
    value: int,
    *,
    name: str,
) -> None:
    """Validate a positive integer resource limit."""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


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


def validate_file_size(
    file_path: Path,
    *,
    max_file_size_bytes: int,
    format_name: str,
) -> int:
    """
    Validate a source file's size before reading or parsing it.

    Returns:
        The source file size in bytes.

    Raises:
        ValueError: If the configured limit is invalid, the file cannot
            be inspected, or the file exceeds the configured limit.
    """

    validate_positive_limit(
        max_file_size_bytes,
        name="max_file_size_bytes",
    )

    path = Path(file_path)

    try:
        file_size = path.stat().st_size
    except OSError as exc:
        raise ValueError(
            f"Unable to read {format_name} file '{path.name}'."
        ) from exc

    if file_size > max_file_size_bytes:
        raise ValueError(
            f"{format_name} file '{path.name}' exceeds the maximum "
            f"allowed size of {max_file_size_bytes} bytes."
        )

    return file_size


def validate_zip_archive(
    file_path: Path,
    *,
    max_archive_size_bytes: int = DEFAULT_MAX_ARCHIVE_SIZE_BYTES,
    max_entries: int = DEFAULT_MAX_ARCHIVE_ENTRIES,
    max_total_uncompressed_size_bytes: int = (
        DEFAULT_MAX_UNCOMPRESSED_SIZE_BYTES
    ),
    max_entry_size_bytes: int = DEFAULT_MAX_ARCHIVE_ENTRY_SIZE_BYTES,
    max_compression_ratio: float = DEFAULT_MAX_COMPRESSION_RATIO,
) -> None:
    """
    Validate ZIP archive metadata against resource-exhaustion limits.

    The function inspects the central directory only. It does not extract
    or decompress archive entries.
    """

    integer_limits = {
        "max_archive_size_bytes": max_archive_size_bytes,
        "max_entries": max_entries,
        "max_total_uncompressed_size_bytes": (
            max_total_uncompressed_size_bytes
        ),
        "max_entry_size_bytes": max_entry_size_bytes,
    }

    for name, value in integer_limits.items():
        validate_positive_limit(value, name=name)

    if (
        isinstance(max_compression_ratio, bool)
        or not isinstance(max_compression_ratio, (int, float))
        or not math.isfinite(max_compression_ratio)
        or max_compression_ratio <= 0
    ):
        raise ValueError(
            "max_compression_ratio must be a positive finite number."
        )

    path = Path(file_path)

    try:
        archive_size = path.stat().st_size
    except OSError as exc:
        raise ValueError(
            f"Unable to inspect archive '{path.name}'."
        ) from exc

    if archive_size > max_archive_size_bytes:
        raise ValueError(
            f"Archive '{path.name}' is {archive_size} bytes; "
            f"the maximum permitted size is "
            f"{max_archive_size_bytes} bytes."
        )

    with ZipFile(path) as archive:
        entries = archive.infolist()

        if len(entries) > max_entries:
            raise ValueError(
                f"Archive '{path.name}' contains {len(entries)} entries; "
                f"the maximum permitted count is {max_entries}."
            )

        total_uncompressed_size = 0

        for entry in entries:
            if entry.flag_bits & 0x1:
                raise ValueError(
                    f"Archive '{path.name}' contains an encrypted entry."
                )

            if entry.file_size > max_entry_size_bytes:
                raise ValueError(
                    f"Archive '{path.name}' contains an entry larger than "
                    f"the maximum permitted size of "
                    f"{max_entry_size_bytes} bytes."
                )

            total_uncompressed_size += entry.file_size

            if (
                total_uncompressed_size
                > max_total_uncompressed_size_bytes
            ):
                raise ValueError(
                    f"Archive '{path.name}' exceeds the maximum total "
                    f"uncompressed size of "
                    f"{max_total_uncompressed_size_bytes} bytes."
                )

            if entry.file_size > 0:
                if entry.compress_size == 0:
                    raise ValueError(
                        f"Archive '{path.name}' contains an entry with "
                        "an invalid compression ratio."
                    )

                compression_ratio = (
                    entry.file_size / entry.compress_size
                )

                if compression_ratio > max_compression_ratio:
                    raise ValueError(
                        f"Archive '{path.name}' contains an entry with "
                        f"compression ratio {compression_ratio:.2f}:1; "
                        f"the maximum permitted ratio is "
                        f"{max_compression_ratio}:1."
                    )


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
