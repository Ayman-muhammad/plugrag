"""
JSON and JSONL document loaders.

JSONLoader:
    Loads a JSON document. A root-level array is split into individual
    records; other root values are treated as one record.

JSONLinesLoader:
    Loads newline-delimited JSON. Each non-empty line becomes an
    independent document.

Both loaders preserve record provenance through document metadata and
enforce configurable file-size and record-count limits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from plugrag.domain.models import Document
from plugrag.infrastructure.loaders._utils import (
    create_document,
    validate_source_file,
)

DEFAULT_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_RECORDS = 100_000


def _validate_positive_limit(
    value: int,
    *,
    name: str,
) -> None:
    """Validate a positive integer resource limit."""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _validate_file_size(
    file_path: Path,
    *,
    max_file_size_bytes: int,
) -> None:
    """Reject files that exceed the configured source-size limit."""

    file_size = file_path.stat().st_size

    if file_size > max_file_size_bytes:
        raise ValueError(
            f"File '{file_path.name}' exceeds the maximum allowed "
            f"size of {max_file_size_bytes} bytes."
        )


def _reject_nonstandard_constant(value: str) -> None:
    """
    Reject non-standard JSON constants such as NaN and Infinity.

    Python's JSON decoder accepts these by default, although they are
    not part of the JSON specification.
    """

    raise ValueError(f"Non-standard JSON constant is not permitted: {value}")


def _serialize_record(record: Any) -> str:
    """
    Convert a structured Python value into readable JSON text.

    Unicode characters are preserved, and indentation improves
    readability for downstream chunking and retrieval.
    """

    return json.dumps(
        record,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )


def _create_record_document(
    *,
    file_path: Path,
    content: str,
    record_index: int,
    metadata: dict[str, Any],
    format_name: str,
) -> Document:
    """
    Create a domain Document with a record-specific identifier.

    The shared document factory generates a deterministic base ID
    from the source path. The record suffix makes IDs unique when
    multiple records originate from the same file.
    """

    document = create_document(
        file_path=file_path,
        content=content,
        format_name=format_name,
        metadata={
            "record_index": record_index,
            **metadata,
        },
    )

    document.document_id = (
        f"{document.document_id}_record_{record_index}"
    )

    return document


class JSONLoader:
    """Extract individual records from standard JSON files."""

    SUPPORTED_EXTENSIONS = (".json",)

    def __init__(
        self,
        *,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
        max_records: int = DEFAULT_MAX_RECORDS,
    ) -> None:
        _validate_positive_limit(
            max_file_size_bytes,
            name="max_file_size_bytes",
        )
        _validate_positive_limit(
            max_records,
            name="max_records",
        )

        self.max_file_size_bytes = max_file_size_bytes
        self.max_records = max_records

    def load(self, file_path: Path) -> list[Document]:
        """
        Load a JSON file into one or more domain Documents.

        Root-level JSON arrays produce one Document per array element.
        Other root-level JSON values produce one Document.

        Args:
            file_path: Path to the JSON source file.

        Returns:
            Documents containing serialized JSON records.

        Raises:
            FileNotFoundError: If the source file does not exist.
            ValueError: If the file is invalid, unreadable, empty,
                or exceeds configured resource limits.
        """

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        try:
            _validate_file_size(
                path,
                max_file_size_bytes=self.max_file_size_bytes,
            )

        except OSError as exc:
            raise ValueError(
                f"Unable to read JSON file '{path.name}'."
            ) from exc

        except ValueError:
            raise

        try:
            raw_content = path.read_text(encoding="utf-8-sig")

            if not raw_content.strip():
                raise ValueError(
                    f"JSON file is empty: {path.name}"
                )

            data = json.loads(
                raw_content,
                parse_constant=_reject_nonstandard_constant,
            )

        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in '{path.name}' at line "
                f"{exc.lineno}, column {exc.colno}: {exc.msg}"
            ) from exc

        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"Unable to read JSON file '{path.name}'."
            ) from exc

        except ValueError as exc:
            raise ValueError(
                f"Unable to parse JSON file '{path.name}': {exc}"
            ) from exc

        records = data if isinstance(data, list) else [data]

        if not records:
            raise ValueError(
                f"No records found in JSON file: {path.name}"
            )

        record_count = len(records)

        if record_count > self.max_records:
            raise ValueError(
                f"JSON file '{path.name}' contains {record_count} "
                f"records, exceeding the maximum of {self.max_records}."
            )

        documents: list[Document] = []

        for index, record in enumerate(records, start=1):
            documents.append(
                _create_record_document(
                    file_path=path,
                    content=_serialize_record(record),
                    record_index=index,
                    format_name="json",
                    metadata={
                        "record_count": record_count,
                        "record_type": type(record).__name__,
                        "root_type": type(data).__name__,
                    },
                )
            )

        return documents


class JSONLinesLoader:
    """Extract individual records from newline-delimited JSON files."""

    SUPPORTED_EXTENSIONS = (".jsonl",)

    def __init__(
        self,
        *,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
        max_records: int = DEFAULT_MAX_RECORDS,
    ) -> None:
        _validate_positive_limit(
            max_file_size_bytes,
            name="max_file_size_bytes",
        )
        _validate_positive_limit(
            max_records,
            name="max_records",
        )

        self.max_file_size_bytes = max_file_size_bytes
        self.max_records = max_records

    def load(self, file_path: Path) -> list[Document]:
        """
        Load a JSONL file into one Document per non-empty line.

        Blank lines are ignored. Original line numbers are preserved
        in metadata so that source records remain traceable.

        A first pass counts non-empty lines and enforces the record
        limit. A second pass parses and creates documents incrementally,
        without retaining an intermediate collection of parsed records.

        Args:
            file_path: Path to the JSONL source file.

        Returns:
            One Document per valid JSON record.

        Raises:
            FileNotFoundError: If the source file does not exist.
            ValueError: If any non-empty line contains invalid JSON,
                if the file contains no records, or if configured
                resource limits are exceeded.
        """

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        try:
            _validate_file_size(
                path,
                max_file_size_bytes=self.max_file_size_bytes,
            )

        except OSError as exc:
            raise ValueError(
                f"Unable to read JSONL file '{path.name}'."
            ) from exc

        except ValueError:
            raise

        try:
            record_count = 0

            with path.open(
                "r",
                encoding="utf-8-sig",
            ) as source:
                for line in source:
                    if not line.strip():
                        continue

                    record_count += 1

                    if record_count > self.max_records:
                        raise ValueError(
                            f"JSONL file '{path.name}' contains more "
                            f"than the maximum of {self.max_records} "
                            "records."
                        )

        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"Unable to read JSONL file '{path.name}'."
            ) from exc

        if record_count == 0:
            raise ValueError(
                f"No records found in JSONL file: {path.name}"
            )

        documents: list[Document] = []

        try:
            with path.open(
                "r",
                encoding="utf-8-sig",
            ) as source:
                for line_number, line in enumerate(source, start=1):
                    if not line.strip():
                        continue

                    record_index = len(documents) + 1

                    try:
                        record = json.loads(
                            line,
                            parse_constant=_reject_nonstandard_constant,
                        )

                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Invalid JSONL record in '{path.name}' "
                            f"at line {line_number}, column {exc.colno}: "
                            f"{exc.msg}"
                        ) from exc

                    except ValueError as exc:
                        raise ValueError(
                            f"Invalid JSONL record in '{path.name}' "
                            f"at line {line_number}: {exc}"
                        ) from exc

                    documents.append(
                        _create_record_document(
                            file_path=path,
                            content=_serialize_record(record),
                            record_index=record_index,
                            format_name="jsonl",
                            metadata={
                                "record_count": record_count,
                                "record_type": type(record).__name__,
                                "line_number": line_number,
                            },
                        )
                    )

        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"Unable to read JSONL file '{path.name}'."
            ) from exc

        return documents