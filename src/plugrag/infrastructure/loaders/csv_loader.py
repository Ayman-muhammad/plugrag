
"""
CSV document loader for PlugRAG.

Each non-empty CSV data row becomes one domain Document.

Design guarantees:
    - Uses Python's standard-library CSV parser.
    - Correctly handles quoted delimiters and multiline fields.
    - Preserves column names and their corresponding values.
    - Preserves logical record indices and physical source line numbers.
    - Rejects duplicate or empty headers.
    - Rejects malformed rows instead of silently discarding data.
    - Supports UTF-8 files with or without a BOM.
    - Enforces configurable input and extraction limits.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from plugrag.domain.models import Document
from plugrag.infrastructure.loaders._utils import (
    create_document,
    validate_source_file,
)


class CSVLoader:
    """Extract individual, semantically labelled records from CSV files."""

    SUPPORTED_EXTENSIONS = (".csv",)

    DEFAULT_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024
    DEFAULT_MAX_FIELD_SIZE_CHARS = 1_000_000
    DEFAULT_MAX_RECORDS = 100_000

    def __init__(
        self,
        *,
        delimiter: str = ",",
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
        max_field_size_chars: int = DEFAULT_MAX_FIELD_SIZE_CHARS,
        max_records: int = DEFAULT_MAX_RECORDS,
    ) -> None:
        """
        Configure the CSV loader.

        Args:
            delimiter: Single-character field delimiter.
            max_file_size_bytes: Maximum accepted source file size.
            max_field_size_chars: Maximum accepted size of an individual
                parsed field.
            max_records: Maximum number of non-empty data records.

        Raises:
            ValueError: If a configuration value is invalid.
        """

        if not isinstance(delimiter, str) or len(delimiter) != 1:
            raise ValueError("CSV delimiter must be exactly one character.")

        if delimiter in {'"', "\r", "\n"}:
            raise ValueError("CSV delimiter cannot be a quote or newline.")

        self._validate_positive_limit(
            "max_file_size_bytes",
            max_file_size_bytes,
        )
        self._validate_positive_limit(
            "max_field_size_chars",
            max_field_size_chars,
        )
        self._validate_positive_limit(
            "max_records",
            max_records,
        )

        self.delimiter = delimiter
        self.max_file_size_bytes = max_file_size_bytes
        self.max_field_size_chars = max_field_size_chars
        self.max_records = max_records

    @staticmethod
    def _validate_positive_limit(name: str, value: int) -> None:
        """Validate that a configured resource limit is a positive integer."""

        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    def load(self, file_path: Path) -> list[Document]:
        """
        Load a CSV file into one Document per non-empty data row.

        The first CSV record is interpreted as the header. Every subsequent
        non-empty record must contain exactly the same number of fields.

        Values are retained as strings because CSV does not define a
        universal type system. Downstream application services may perform
        domain-specific type conversion when required.

        Args:
            file_path: Path to the CSV source file.

        Returns:
            A list of row-level domain Documents.

        Raises:
            FileNotFoundError: If the source file does not exist.
            ValueError: If the file is invalid, exceeds configured limits,
                has invalid headers, or contains malformed records.
        """

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        self._validate_file_size(path)

        documents: list[Document] = []

        try:
            with path.open(
                mode="r",
                encoding="utf-8-sig",
                newline="",
            ) as source:
                reader = csv.reader(
                    source,
                    delimiter=self.delimiter,
                    strict=True,
                )

                headers = self._read_headers(reader, path)

                for row in reader:
                    physical_line_number = reader.line_num

                    if self._is_empty_row(row):
                        continue

                    self._validate_row(
                        row=row,
                        headers=headers,
                        file_name=path.name,
                        line_number=physical_line_number,
                    )

                    self._validate_field_sizes(
                        row=row,
                        file_name=path.name,
                        line_number=physical_line_number,
                    )

                    record_index = len(documents) + 1

                    if record_index > self.max_records:
                        raise ValueError(
                            f"CSV file '{path.name}' exceeds the maximum "
                            f"record count of {self.max_records}."
                        )

                    record = dict(zip(headers, row, strict=True))

                    document = self._create_record_document(
                        file_path=path,
                        record=record,
                        record_index=record_index,
                        physical_line_number=physical_line_number,
                        headers=headers,
                    )

                    documents.append(document)

        except csv.Error as exc:
            raise ValueError(
                f"Malformed CSV file '{path.name}': {exc}"
            ) from exc

        except UnicodeDecodeError as exc:
            raise ValueError(
                f"CSV file '{path.name}' is not valid UTF-8. "
                "Save it using UTF-8 encoding and try again."
            ) from exc

        except OSError as exc:
            raise ValueError(
                f"Unable to read CSV file '{path.name}': {exc}"
            ) from exc

        if not documents:
            raise ValueError(
                f"No data records found in CSV file: {path.name}"
            )

        total_records = len(documents)

        for document in documents:
            document.metadata["record_count"] = total_records

        return documents

    def _validate_file_size(self, path: Path) -> None:
        """Reject source files that exceed the configured size limit."""

        try:
            file_size = path.stat().st_size
        except OSError as exc:
            raise ValueError(
                f"Unable to inspect CSV file '{path.name}'."
            ) from exc

        if file_size > self.max_file_size_bytes:
            raise ValueError(
                f"CSV file '{path.name}' is {file_size} bytes; "
                f"the configured maximum is "
                f"{self.max_file_size_bytes} bytes."
            )

    @staticmethod
    def _is_empty_row(row: list[str]) -> bool:
        """Identify physically empty or entirely whitespace-only records."""

        return not row or all(not value.strip() for value in row)

    def _read_headers(
        self,
        reader: Any,
        path: Path,
    ) -> list[str]:
        """
        Read and validate the first CSV record as column headers.

        Header whitespace is trimmed. Duplicate detection is
        case-insensitive to avoid ambiguous record dictionaries.
        """

        try:
            headers = next(reader)
        except StopIteration as exc:
            raise ValueError(
                f"CSV file has no header row: {path.name}"
            ) from exc

        if not headers or self._is_empty_row(headers):
            raise ValueError(
                f"CSV file has an empty header row: {path.name}"
            )

        normalized_headers = [header.strip() for header in headers]

        if any(not header for header in normalized_headers):
            raise ValueError(
                f"CSV file '{path.name}' contains an empty column name."
            )

        seen_headers: set[str] = set()

        for header in normalized_headers:
            normalized = header.casefold()

            if normalized in seen_headers:
                raise ValueError(
                    f"CSV file '{path.name}' contains duplicate "
                    f"column name: '{header}'."
                )

            seen_headers.add(normalized)

        return normalized_headers

    @staticmethod
    def _validate_row(
        *,
        row: list[str],
        headers: list[str],
        file_name: str,
        line_number: int,
    ) -> None:
        """Ensure every data record matches the header column count."""

        if len(row) != len(headers):
            raise ValueError(
                f"CSV file '{file_name}' has an inconsistent record "
                f"ending at line {line_number}: expected "
                f"{len(headers)} fields but found {len(row)}."
            )

    def _validate_field_sizes(
        self,
        *,
        row: list[str],
        file_name: str,
        line_number: int,
    ) -> None:
        """Reject fields exceeding the configured character limit."""

        for field_index, value in enumerate(row, start=1):
            if len(value) > self.max_field_size_chars:
                raise ValueError(
                    f"CSV file '{file_name}' contains a field exceeding "
                    f"{self.max_field_size_chars} characters at "
                    f"line {line_number}, column {field_index}."
                )

    @staticmethod
    def _create_record_document(
        *,
        file_path: Path,
        record: dict[str, str],
        record_index: int,
        physical_line_number: int,
        headers: list[str],
    ) -> Document:
        """Create a row-level Document with provenance metadata."""

        content = json.dumps(
            record,
            ensure_ascii=False,
            indent=2,
        )

        document = create_document(
            file_path=file_path,
            content=content,
            format_name="csv",
            metadata={
                "record_index": record_index,
                "physical_line_number": physical_line_number,
                "column_count": len(headers),
                "columns": headers,
                "record_type": "csv_row",
            },
        )

        document.document_id = (
            f"{document.document_id}_record_{record_index}"
        )

        return document
