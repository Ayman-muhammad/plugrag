
"""Unit tests for the PlugRAG XLSX document loader."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
from openpyxl import Workbook

from plugrag.infrastructure.loaders.xlsx_loader import XLSXLoader


def create_workbook(path: Path, sheets: dict[str, list[list]]) -> Path:
    """Create a workbook from worksheet names and row data."""

    workbook = Workbook()
    default_sheet = workbook.active
    assert default_sheet is not None

    first_sheet = True

    for sheet_name, rows in sheets.items():
        if first_sheet:
            worksheet = default_sheet
            worksheet.title = sheet_name
            first_sheet = False
        else:
            worksheet = workbook.create_sheet(title=sheet_name)

        for row in rows:
            worksheet.append(row)

    workbook.save(path)
    workbook.close()

    return path


def read_content(document) -> dict:
    """Decode a Document's JSON record content."""

    return json.loads(document.content)


def test_loads_records_from_a_single_worksheet(tmp_path: Path) -> None:
    """Each non-empty data row should become one Document."""

    path = create_workbook(
        tmp_path / "customers.xlsx",
        {
            "Customers": [
                ["customer_id", "name", "city"],
                [1, "Amina", "Nairobi"],
                [2, "John", "Thika"],
            ],
        },
    )

    documents = XLSXLoader().load(path)

    assert len(documents) == 2
    assert read_content(documents[0]) == {
        "customer_id": 1,
        "name": "Amina",
        "city": "Nairobi",
    }
    assert read_content(documents[1]) == {
        "customer_id": 2,
        "name": "John",
        "city": "Thika",
    }


def test_loads_records_from_multiple_worksheets(tmp_path: Path) -> None:
    """Records from every worksheet should be extracted."""

    path = create_workbook(
        tmp_path / "sales.xlsx",
        {
            "January": [
                ["product", "sales"],
                ["Laptop", 10],
            ],
            "February": [
                ["product", "sales"],
                ["Phone", 20],
            ],
        },
    )

    documents = XLSXLoader().load(path)

    assert len(documents) == 2
    assert [document.metadata["worksheet_name"] for document in documents] == [
        "January",
        "February",
    ]
    assert [document.metadata["worksheet_index"] for document in documents] == [
        1,
        2,
    ]


def test_skips_leading_empty_rows_and_detects_header_row(
    tmp_path: Path,
) -> None:
    """The first non-empty row should be used as the worksheet header."""

    path = create_workbook(
        tmp_path / "leading_rows.xlsx",
        {
            "Data": [
                [None, None],
                ["", "   "],
                ["id", "name"],
                [1, "Amina"],
            ],
        },
    )

    documents = XLSXLoader().load(path)

    assert len(documents) == 1
    assert documents[0].metadata["header_row_number"] == 3
    assert documents[0].metadata["excel_row_number"] == 4


def test_skips_empty_rows_between_records(tmp_path: Path) -> None:
    """Blank rows should not create Documents or change source row numbers."""

    path = create_workbook(
        tmp_path / "blank_rows.xlsx",
        {
            "Data": [
                ["id", "name"],
                [1, "Amina"],
                [None, None],
                ["", "   "],
                [2, "John"],
            ],
        },
    )

    documents = XLSXLoader().load(path)

    assert len(documents) == 2
    assert documents[0].metadata["excel_row_number"] == 2
    assert documents[1].metadata["excel_row_number"] == 5


def test_preserves_missing_cells_as_json_null(tmp_path: Path) -> None:
    """Missing trailing cells should be represented as JSON null."""

    path = create_workbook(
        tmp_path / "missing_values.xlsx",
        {
            "Data": [
                ["id", "name", "city"],
                [1, "Amina"],
            ],
        },
    )

    documents = XLSXLoader().load(path)

    assert read_content(documents[0]) == {
        "id": 1,
        "name": "Amina",
        "city": None,
    }


def test_preserves_numeric_zero_and_boolean_false(tmp_path: Path) -> None:
    """Zero and False are data values, not empty cells."""

    path = create_workbook(
        tmp_path / "false_values.xlsx",
        {
            "Data": [
                ["quantity", "active"],
                [0, False],
            ],
        },
    )

    documents = XLSXLoader().load(path)

    assert len(documents) == 1
    assert read_content(documents[0]) == {
        "quantity": 0,
        "active": False,
    }


def test_preserves_formula_expressions(tmp_path: Path) -> None:
    """Formula cells should not be replaced by cached calculated values."""

    path = tmp_path / "formulas.xlsx"

    workbook = Workbook()
    worksheet = workbook.active
    assert worksheet is not None

    worksheet.title = "Calculations"
    worksheet.append(["item", "amount", "total"])
    worksheet.append(["Product A", 10, "=B2*2"])

    workbook.save(path)
    workbook.close()

    documents = XLSXLoader().load(path)

    assert read_content(documents[0]) == {
        "item": "Product A",
        "amount": 10,
        "total": "=B2*2",
    }


def test_converts_datetime_values_to_iso_strings(tmp_path: Path) -> None:
    """Datetime cells should be JSON serializable and retain their value."""

    timestamp = datetime(2026, 12, 19, 10, 30, 0)

    path = create_workbook(
        tmp_path / "dates.xlsx",
        {
            "Events": [
                ["event", "created_at"],
                ["Registration", timestamp],
            ],
        },
    )

    documents = XLSXLoader().load(path)

    assert read_content(documents[0]) == {
        "event": "Registration",
        "created_at": "2026-12-19T10:30:00",
    }


def test_trims_header_whitespace(tmp_path: Path) -> None:
    """Whitespace around column names should be removed."""

    path = create_workbook(
        tmp_path / "trimmed_headers.xlsx",
        {
            "Data": [
                ["  customer_id  ", " name "],
                [1, "Amina"],
            ],
        },
    )

    documents = XLSXLoader().load(path)

    assert read_content(documents[0]) == {
        "customer_id": 1,
        "name": "Amina",
    }
    assert documents[0].metadata["columns"] == [
        "customer_id",
        "name",
    ]


def test_rejects_empty_header_names(tmp_path: Path) -> None:
    """A non-empty header row cannot contain an empty column name."""

    path = create_workbook(
        tmp_path / "empty_header.xlsx",
        {
            "Data": [
                ["id", None, "name"],
                [1, "unexpected", "Amina"],
            ],
        },
    )

    with pytest.raises(ValueError, match="empty column name"):
        XLSXLoader().load(path)


def test_rejects_duplicate_headers_case_insensitively(
    tmp_path: Path,
) -> None:
    """Headers that differ only by case are ambiguous."""

    path = create_workbook(
        tmp_path / "duplicate_headers.xlsx",
        {
            "Data": [
                ["Customer", "customer"],
                ["Amina", "Amina"],
            ],
        },
    )

    with pytest.raises(ValueError, match="duplicate column"):
        XLSXLoader().load(path)


def test_rejects_non_empty_values_beyond_declared_headers(
    tmp_path: Path,
) -> None:
    """Extra non-empty cells must not be silently discarded."""

    path = create_workbook(
        tmp_path / "extra_columns.xlsx",
        {
            "Data": [
                ["id", "name"],
                [1, "Amina", "unexpected"],
            ],
        },
    )

    with pytest.raises(ValueError, match="beyond its"):
        XLSXLoader().load(path)


def test_ignores_empty_trailing_cells_beyond_headers(
    tmp_path: Path,
) -> None:
    """Extra trailing blank cells do not represent additional data."""

    path = create_workbook(
        tmp_path / "empty_extra_cells.xlsx",
        {
            "Data": [
                ["id", "name"],
                [1, "Amina", None, None],
            ],
        },
    )

    documents = XLSXLoader().load(path)

    assert len(documents) == 1
    assert read_content(documents[0]) == {
        "id": 1,
        "name": "Amina",
    }


def test_skips_worksheets_without_data(tmp_path: Path) -> None:
    """A workbook may contain empty worksheets alongside populated ones."""

    path = tmp_path / "partially_empty.xlsx"

    workbook = Workbook()
    empty_sheet = workbook.active
    assert empty_sheet is not None
    empty_sheet.title = "Empty"

    populated_sheet = workbook.create_sheet("Populated")
    populated_sheet.append(["id", "name"])
    populated_sheet.append([1, "Amina"])

    workbook.save(path)
    workbook.close()

    documents = XLSXLoader().load(path)

    assert len(documents) == 1
    assert documents[0].metadata["worksheet_name"] == "Populated"
    assert documents[0].metadata["worksheet_index"] == 2


def test_preserves_worksheet_visibility_metadata(tmp_path: Path) -> None:
    """Worksheet visibility state should be available as provenance."""

    path = tmp_path / "hidden_sheet.xlsx"

    workbook = Workbook()
    worksheet = workbook.active
    assert worksheet is not None

    worksheet.title = "Internal"
    worksheet.sheet_state = "hidden"
    worksheet.append(["id", "name"])
    worksheet.append([1, "Amina"])

    # Excel requires at least one visible worksheet in a workbook.
    visible_sheet = workbook.create_sheet("Visible")
    visible_sheet.append(["status"])
    visible_sheet.append(["active"])

    workbook.save(path)
    workbook.close()

    documents = XLSXLoader().load(path)

    internal_document = next(
        document
        for document in documents
        if document.metadata["worksheet_name"] == "Internal"
    )

    assert internal_document.metadata["worksheet_state"] == "hidden"


def test_generates_unique_document_ids_across_sheets(
    tmp_path: Path,
) -> None:
    """Different worksheet records must have distinct identifiers."""

    path = create_workbook(
        tmp_path / "unique_ids.xlsx",
        {
            "First": [
                ["id"],
                [1],
                [2],
            ],
            "Second": [
                ["id"],
                [1],
            ],
        },
    )

    documents = XLSXLoader().load(path)
    document_ids = [document.document_id for document in documents]

    assert len(document_ids) == 3
    assert len(set(document_ids)) == 3


def test_document_ids_are_deterministic_for_the_same_source(
    tmp_path: Path,
) -> None:
    """Repeated ingestion of the same file should produce stable IDs."""

    path = create_workbook(
        tmp_path / "stable_ids.xlsx",
        {
            "Data": [
                ["id"],
                [1],
                [2],
            ],
        },
    )

    first_run = XLSXLoader().load(path)
    second_run = XLSXLoader().load(path)

    assert [doc.document_id for doc in first_run] == [
        doc.document_id for doc in second_run
    ]


def test_adds_workbook_record_count_to_all_documents(
    tmp_path: Path,
) -> None:
    """Every Document should know the total number of extracted records."""

    path = create_workbook(
        tmp_path / "record_count.xlsx",
        {
            "First": [
                ["id"],
                [1],
            ],
            "Second": [
                ["id"],
                [2],
                [3],
            ],
        },
    )

    documents = XLSXLoader().load(path)

    assert len(documents) == 3
    assert all(
        document.metadata["workbook_record_count"] == 3
        for document in documents
    )


def test_tracks_record_indices_per_sheet_and_workbook(
    tmp_path: Path,
) -> None:
    """Both local and workbook-wide record indices should be available."""

    path = create_workbook(
        tmp_path / "record_indices.xlsx",
        {
            "First": [
                ["id"],
                [1],
                [2],
            ],
            "Second": [
                ["id"],
                [3],
            ],
        },
    )

    documents = XLSXLoader().load(path)

    assert [
        document.metadata["record_index"] for document in documents
    ] == [1, 2, 1]

    assert [
        document.metadata["workbook_record_index"]
        for document in documents
    ] == [1, 2, 3]


def test_rejects_workbook_without_data_records(tmp_path: Path) -> None:
    """A workbook without any data rows should fail clearly."""

    path = create_workbook(
        tmp_path / "no_records.xlsx",
        {
            "HeadersOnly": [
                ["id", "name"],
            ],
            "Empty": [],
        },
    )

    with pytest.raises(ValueError, match="No data records found"):
        XLSXLoader().load(path)


def test_rejects_workbook_with_only_empty_worksheets(
    tmp_path: Path,
) -> None:
    """An entirely empty workbook should not produce an empty result."""

    path = tmp_path / "empty_workbook.xlsx"

    workbook = Workbook()
    workbook.save(path)
    workbook.close()

    with pytest.raises(ValueError, match="No data records found"):
        XLSXLoader().load(path)


def test_rejects_missing_source_file(tmp_path: Path) -> None:
    """A missing source file should raise FileNotFoundError."""

    path = tmp_path / "missing.xlsx"

    with pytest.raises(FileNotFoundError):
        XLSXLoader().load(path)


def test_rejects_unsupported_extension(tmp_path: Path) -> None:
    """The XLSX loader should not accept other file formats."""

    path = tmp_path / "data.csv"
    path.write_text("id,name\n1,Amina\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported extension"):
        XLSXLoader().load(path)


def test_rejects_corrupted_workbook(tmp_path: Path) -> None:
    """A non-XLSX file with an XLSX extension should fail cleanly."""

    path = tmp_path / "corrupted.xlsx"
    path.write_text("This is not a valid XLSX workbook.", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid or corrupted XLSX"):
        XLSXLoader().load(path)


def test_enforces_file_size_limit(tmp_path: Path) -> None:
    """The loader should reject workbooks larger than its configured limit."""

    path = create_workbook(
        tmp_path / "large.xlsx",
        {
            "Data": [
                ["id", "description"],
                [1, "A" * 1_000],
            ],
        },
    )

    loader = XLSXLoader(max_file_size_bytes=10)

    with pytest.raises(ValueError, match="configured maximum"):
        loader.load(path)


def test_enforces_maximum_record_count(tmp_path: Path) -> None:
    """The maximum record limit applies across all worksheets."""

    path = create_workbook(
        tmp_path / "too_many_records.xlsx",
        {
            "First": [
                ["id"],
                [1],
                [2],
            ],
            "Second": [
                ["id"],
                [3],
            ],
        },
    )

    loader = XLSXLoader(max_records=2)

    with pytest.raises(ValueError, match="maximum record count"):
        loader.load(path)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("max_file_size_bytes", 0),
        ("max_file_size_bytes", -1),
        ("max_file_size_bytes", True),
        ("max_records", 0),
        ("max_records", -1),
        ("max_records", False),
        ("max_records", 1.5),
    ],
)
def test_rejects_invalid_configuration(
    name: str,
    value: object,
) -> None:
    """Resource limits must be positive integers, not booleans."""

    with pytest.raises(ValueError, match=name):
        XLSXLoader(**{name: value})
