"""Resource-limit and behavior tests for JSON and JSONL loaders."""

import json
from pathlib import Path

import pytest

from plugrag.infrastructure.loaders.json_loader import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
    DEFAULT_MAX_RECORDS,
    JSONLinesLoader,
    JSONLoader,
)


@pytest.mark.parametrize(
    "loader_class",
    [JSONLoader, JSONLinesLoader],
)
def test_loaders_use_bounded_default_limits(loader_class: type) -> None:
    loader = loader_class()

    assert loader.max_file_size_bytes == DEFAULT_MAX_FILE_SIZE_BYTES
    assert loader.max_records == DEFAULT_MAX_RECORDS


@pytest.mark.parametrize(
    "loader_class",
    [JSONLoader, JSONLinesLoader],
)
@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("max_file_size_bytes", 0),
        ("max_file_size_bytes", -1),
        ("max_file_size_bytes", True),
        ("max_records", 0),
        ("max_records", -1),
        ("max_records", True),
    ],
)
def test_loaders_reject_invalid_resource_limits(
    loader_class: type,
    argument: str,
    value: int,
) -> None:
    with pytest.raises(ValueError):
        loader_class(**{argument: value})


def test_json_loader_accepts_custom_resource_limits(
    tmp_path: Path,
) -> None:
    path = tmp_path / "records.json"
    path.write_text('[{"id": 1}, {"id": 2}]', encoding="utf-8")

    documents = JSONLoader(
        max_file_size_bytes=1024,
        max_records=2,
    ).load(path)

    assert len(documents) == 2


def test_json_loader_rejects_file_exceeding_size_limit(
    tmp_path: Path,
) -> None:
    path = tmp_path / "large.json"
    path.write_text('{"value": "123456789"}', encoding="utf-8")

    with pytest.raises(ValueError, match="maximum allowed size"):
        JSONLoader(max_file_size_bytes=5).load(path)


def test_json_loader_rejects_too_many_root_array_records(
    tmp_path: Path,
) -> None:
    path = tmp_path / "records.json"
    path.write_text('[{"id": 1}, {"id": 2}, {"id": 3}]', encoding="utf-8")

    with pytest.raises(ValueError, match="exceeding the maximum"):
        JSONLoader(max_records=2).load(path)


def test_json_loader_preserves_root_array_metadata(
    tmp_path: Path,
) -> None:
    path = tmp_path / "records.json"
    path.write_text(
        '[{"id": 1}, {"id": 2}]',
        encoding="utf-8",
    )

    documents = JSONLoader().load(path)

    assert len(documents) == 2
    assert documents[0].metadata["record_index"] == 1
    assert documents[1].metadata["record_index"] == 2
    assert documents[0].metadata["record_count"] == 2
    assert documents[1].metadata["record_count"] == 2
    assert documents[0].metadata["record_type"] == "dict"
    assert documents[0].metadata["root_type"] == "list"
    assert documents[0].document_id != documents[1].document_id


def test_json_loader_preserves_single_root_value(
    tmp_path: Path,
) -> None:
    path = tmp_path / "value.json"
    path.write_text('{"name": "PlugRAG"}', encoding="utf-8")

    documents = JSONLoader().load(path)

    assert len(documents) == 1
    assert documents[0].metadata["record_count"] == 1
    assert documents[0].metadata["record_type"] == "dict"
    assert documents[0].metadata["root_type"] == "dict"
    assert json.loads(documents[0].content) == {"name": "PlugRAG"}


def test_json_loader_rejects_empty_root_array(
    tmp_path: Path,
) -> None:
    path = tmp_path / "empty.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="No records found"):
        JSONLoader().load(path)


def test_json_loader_rejects_nonstandard_constants(
    tmp_path: Path,
) -> None:
    path = tmp_path / "invalid.json"
    path.write_text('{"value": NaN}', encoding="utf-8")

    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        JSONLoader().load(path)


def test_json_loader_rejects_invalid_json(
    tmp_path: Path,
) -> None:
    path = tmp_path / "invalid.json"
    path.write_text('{"value": ', encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        JSONLoader().load(path)


def test_jsonl_loader_rejects_file_exceeding_size_limit(
    tmp_path: Path,
) -> None:
    path = tmp_path / "large.jsonl"
    path.write_text('{"value": "123456789"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="maximum allowed size"):
        JSONLinesLoader(max_file_size_bytes=5).load(path)


def test_jsonl_loader_rejects_too_many_records(
    tmp_path: Path,
) -> None:
    path = tmp_path / "records.jsonl"
    path.write_text(
        '{"id": 1}\n{"id": 2}\n{"id": 3}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="maximum of 2 records"):
        JSONLinesLoader(max_records=2).load(path)


def test_jsonl_loader_preserves_line_numbers_and_record_metadata(
    tmp_path: Path,
) -> None:
    path = tmp_path / "records.jsonl"
    path.write_text(
        '{"id": 1}\n'
        '\n'
        '{"id": 2}\n'
        '   \n'
        '{"id": 3}\n',
        encoding="utf-8",
    )

    documents = JSONLinesLoader().load(path)

    assert len(documents) == 3
    assert [
        document.metadata["line_number"]
        for document in documents
    ] == [1, 3, 5]

    assert [
        document.metadata["record_index"]
        for document in documents
    ] == [1, 2, 3]

    assert all(
        document.metadata["record_count"] == 3
        for document in documents
    )

    assert documents[0].document_id != documents[1].document_id


def test_jsonl_loader_accepts_custom_resource_limits(
    tmp_path: Path,
) -> None:
    path = tmp_path / "records.jsonl"
    path.write_text('{"id": 1}\n{"id": 2}\n', encoding="utf-8")

    documents = JSONLinesLoader(
        max_file_size_bytes=1024,
        max_records=2,
    ).load(path)

    assert len(documents) == 2


def test_jsonl_loader_rejects_empty_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No records found"):
        JSONLinesLoader().load(path)


def test_jsonl_loader_rejects_blank_lines_only(
    tmp_path: Path,
) -> None:
    path = tmp_path / "blank.jsonl"
    path.write_text("\n   \n\t\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No records found"):
        JSONLinesLoader().load(path)


def test_jsonl_loader_reports_invalid_record_line_number(
    tmp_path: Path,
) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_text('{"id": 1}\nnot-json\n', encoding="utf-8")

    with pytest.raises(ValueError, match="at line 2"):
        JSONLinesLoader().load(path)


def test_jsonl_loader_rejects_nonstandard_constants(
    tmp_path: Path,
) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_text('{"value": Infinity}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        JSONLinesLoader().load(path)