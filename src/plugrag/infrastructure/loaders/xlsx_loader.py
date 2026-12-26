"""
XLSX document loader for PlugRAG.

Each non-empty data row in each worksheet becomes one domain Document.

Design guarantees:
    - Uses openpyxl in read-only mode to limit memory consumption.
    - Supports workbooks containing multiple worksheets.
    - Finds the first non-empty row in each worksheet and treats it as
      that worksheet's header.
    - Preserves worksheet names, worksheet indices, header row numbers,
      and original Excel row numbers.
    - Preserves missing cell values as JSON null.
    - Rejects empty or duplicate headers.
    - Rejects non-empty data beyond the declared header columns.
    - Preserves formulas as formula expressions; it does not calculate them.
    - Converts date and time values into JSON-compatible ISO strings.
    - Enforces configurable file-size and record-count limits.
    - Validates ZIP archive resource limits before workbook parsing.
    - Closes the workbook after extraction, including on failure.

The loader deliberately does not infer business-specific data types.
Excel cell values are retained in their natural Python representations
where possible, with date/time values normalized for JSON serialization.
"""

from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from plugrag.domain.models import Document
from plugrag.infrastructure.loaders._utils import (
    create_document,
    validate_source_file,
    validate_zip_archive,
)


class XLSXLoader:
    """Extract individual, provenance-aware records from XLSX workbooks."""

    SUPPORTED_EXTENSIONS = (".xlsx",)

    DEFAULT_MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024
    DEFAULT_MAX_RECORDS = 100_000

    def __init__(
        self,
        *,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
        max_records: int = DEFAULT_MAX_RECORDS,
    ) -> None:
        """
        Configure the XLSX loader.

        Args:
            max_file_size_bytes: Maximum accepted workbook size.
            max_records: Maximum number of extracted data rows across
                the entire workbook.

        Raises:
            ValueError: If a configuration value is not a positive integer.
        """

        self._validate_positive_limit(
            "max_file_size_bytes",
            max_file_size_bytes,
        )
        self._validate_positive_limit(
            "max_records",
            max_records,
        )

        self.max_file_size_bytes = max_file_size_bytes
        self.max_records = max_records

    @staticmethod
    def _validate_positive_limit(name: str, value: int) -> None:
        """Ensure a resource limit is a positive integer."""

        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    def load(self, file_path: Path) -> list[Document]:
        """
        Load an XLSX workbook into one Document per non-empty data row.

        For each worksheet:
            1. Skip leading empty rows.
            2. Interpret the first non-empty row as its header.
            3. Skip subsequent empty rows.
            4. Convert each remaining row into a Document.

        A workbook may contain worksheets with no data. Such worksheets
        are skipped. The workbook as a whole must contain at least one
        data record.

        Formula cells are read with data_only=False, so formulas remain
        visible as expressions such as '=SUM(B2:B5)'.

        Args:
            file_path: Path to the XLSX workbook.

        Returns:
            A list of row-level domain Documents.

        Raises:
            FileNotFoundError: If the source file does not exist.
            ValueError: If the workbook is invalid, exceeds configured
                limits, has invalid headers, or contains malformed rows.
        """

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        self._validate_file_size(path)

        documents: list[Document] = []
        workbook = None

        try:
            validate_zip_archive(
                path,
                max_archive_size_bytes=self.max_file_size_bytes,
            )

            workbook = load_workbook(
                filename=path,
                read_only=True,
                data_only=False,
                keep_links=False,
            )

            for worksheet_index, worksheet in enumerate(
                workbook.worksheets,
                start=1,
            ):
                worksheet_documents = self._extract_worksheet(
                    worksheet=worksheet,
                    file_path=path,
                    worksheet_index=worksheet_index,
                    current_record_count=len(documents),
                )

                documents.extend(worksheet_documents)

                if len(documents) > self.max_records:
                    raise ValueError(
                        f"XLSX workbook '{path.name}' exceeds the maximum "
                        f"record count of {self.max_records}."
                    )

        except (InvalidFileException, BadZipFile, ParseError, EOFError) as exc:
            raise ValueError(
                f"Invalid or corrupted XLSX workbook '{path.name}': {exc}"
            ) from exc

        except OSError as exc:
            raise ValueError(
                f"Unable to read XLSX workbook '{path.name}': {exc}"
            ) from exc

        finally:
            if workbook is not None:
                workbook.close()

        if not documents:
            raise ValueError(
                f"No data records found in XLSX workbook: {path.name}"
            )

        total_records = len(documents)

        for document in documents:
            document.metadata["workbook_record_count"] = total_records

        return documents

    def _extract_worksheet(
        self,
        *,
        worksheet: Any,
        file_path: Path,
        worksheet_index: int,
        current_record_count: int,
    ) -> list[Document]:
        """
        Extract row-level Documents from a single worksheet.

        The first non-empty row becomes the header. Its original Excel
        row number is retained in each extracted Document's metadata.

        Args:
            worksheet: An openpyxl read-only worksheet.
            file_path: Original workbook path.
            worksheet_index: One-based position in the workbook.
            current_record_count: Number of records already extracted
                from preceding worksheets.

        Returns:
            Documents extracted from this worksheet.
        """

        headers: list[str] | None = None
        header_row_number: int | None = None
        worksheet_documents: list[Document] = []

        for excel_row_number, row in enumerate(
            worksheet.iter_rows(values_only=True),
            start=1,
        ):
            values = list(row)

            if self._is_empty_row(values):
                continue

            if headers is None:
                headers = self._normalize_headers(
                    values=values,
                    file_name=file_path.name,
                    worksheet_name=worksheet.title,
                    row_number=excel_row_number,
                )
                header_row_number = excel_row_number
                continue

            assert header_row_number is not None

            self._validate_data_row(
                values=values,
                headers=headers,
                file_name=file_path.name,
                worksheet_name=worksheet.title,
                row_number=excel_row_number,
            )

            record_index = len(worksheet_documents) + 1
            workbook_record_index = current_record_count + record_index

            if workbook_record_index > self.max_records:
                raise ValueError(
                    f"XLSX workbook '{file_path.name}' exceeds the maximum "
                    f"record count of {self.max_records}."
                )

            record = self._build_record(
                headers=headers,
                values=values,
            )

            document = self._create_record_document(
                file_path=file_path,
                record=record,
                worksheet_name=worksheet.title,
                worksheet_index=worksheet_index,
                worksheet_state=worksheet.sheet_state,
                header_row_number=header_row_number,
                excel_row_number=excel_row_number,
                record_index=record_index,
                workbook_record_index=workbook_record_index,
            )

            worksheet_documents.append(document)

        return worksheet_documents

    @staticmethod
    def _is_empty_row(values: list[Any]) -> bool:
        """
        Identify rows containing no meaningful cell values.

        None and whitespace-only strings are considered empty.
        Numeric zero and boolean False are valid data values.
        """

        return not values or all(
            value is None
            or (isinstance(value, str) and not value.strip())
            for value in values
        )

    @staticmethod
    def _normalize_headers(
        *,
        values: list[Any],
        file_name: str,
        worksheet_name: str,
        row_number: int,
    ) -> list[str]:
        """
        Normalize and validate a worksheet's header row.

        Header values are converted to strings and trimmed. Duplicate
        detection is case-insensitive to prevent ambiguous dictionaries.
        """

        headers = [
            str(value).strip() if value is not None else ""
            for value in values
        ]

        while headers and not headers[-1]:
            headers.pop()

        if not headers:
            raise ValueError(
                f"XLSX workbook '{file_name}', worksheet "
                f"'{worksheet_name}', has an empty header at row "
                f"{row_number}."
            )

        if any(not header for header in headers):
            raise ValueError(
                f"XLSX workbook '{file_name}', worksheet "
                f"'{worksheet_name}', contains an empty column name "
                f"at row {row_number}."
            )

        seen_headers: set[str] = set()

        for header in headers:
            normalized_header = header.casefold()

            if normalized_header in seen_headers:
                raise ValueError(
                    f"XLSX workbook '{file_name}', worksheet "
                    f"'{worksheet_name}', contains duplicate column "
                    f"name: '{header}'."
                )

            seen_headers.add(normalized_header)

        return headers

    @staticmethod
    def _validate_data_row(
        *,
        values: list[Any],
        headers: list[str],
        file_name: str,
        worksheet_name: str,
        row_number: int,
    ) -> None:
        """
        Reject non-empty values that fall beyond the declared headers.

        Shorter rows are allowed and are padded with None during record
        construction. Extra trailing empty cells are also allowed.
        """

        if len(values) <= len(headers):
            return

        extra_values = values[len(headers):]

        if any(
            value is not None
            and not (isinstance(value, str) and not value.strip())
            for value in extra_values
        ):
            raise ValueError(
                f"XLSX workbook '{file_name}', worksheet "
                f"'{worksheet_name}', contains data beyond its "
                f"{len(headers)} declared columns at row {row_number}."
            )

    @classmethod
    def _build_record(
        cls,
        *,
        headers: list[str],
        values: list[Any],
    ) -> dict[str, Any]:
        """
        Construct a JSON-compatible record using the declared headers.

        Missing trailing cells are represented as None, which serializes
        to JSON null. Additional empty cells are ignored.
        """

        record: dict[str, Any] = {}

        for index, header in enumerate(headers):
            value = values[index] if index < len(values) else None
            record[header] = cls._normalize_cell_value(value)

        return record

    @staticmethod
    def _normalize_cell_value(value: Any) -> Any:
        """
        Convert date/time values into JSON-compatible representations.

        Ordinary strings, numbers, booleans, and None are preserved.
        Formula strings are preserved unchanged.
        """

        if isinstance(value, datetime):
            return value.isoformat()

        if isinstance(value, date):
            return value.isoformat()

        if isinstance(value, time):
            return value.isoformat()

        if isinstance(value, timedelta):
            return str(value)

        return value

    @staticmethod
    def _create_record_document(
        *,
        file_path: Path,
        record: dict[str, Any],
        worksheet_name: str,
        worksheet_index: int,
        worksheet_state: str,
        header_row_number: int,
        excel_row_number: int,
        record_index: int,
        workbook_record_index: int,
    ) -> Document:
        """Create a normalized Document with spreadsheet provenance."""

        content = json.dumps(
            record,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

        document = create_document(
            file_path=file_path,
            content=content,
            format_name="xlsx",
            metadata={
                "record_type": "xlsx_row",
                "worksheet_name": worksheet_name,
                "worksheet_index": worksheet_index,
                "worksheet_state": worksheet_state,
                "header_row_number": header_row_number,
                "excel_row_number": excel_row_number,
                "record_index": record_index,
                "workbook_record_index": workbook_record_index,
                "column_count": len(record),
                "columns": list(record.keys()),
                "formula_policy": "preserve_expression",
            },
        )

        document.document_id = (
            f"{document.document_id}"
            f"_sheet_{worksheet_index}"
            f"_record_{record_index}"
        )

        return document

    def _validate_file_size(self, path: Path) -> None:
        """Reject workbooks that exceed the configured file-size limit."""

        try:
            file_size = path.stat().st_size
        except OSError as exc:
            raise ValueError(
                f"Unable to inspect XLSX workbook '{path.name}'."
            ) from exc

        if file_size > self.max_file_size_bytes:
            raise ValueError(
                f"XLSX workbook '{path.name}' is {file_size} bytes; "
                f"the configured maximum is "
                f"{self.max_file_size_bytes} bytes."
            )
