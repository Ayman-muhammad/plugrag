
"""Unit tests for JSON and JSONL document loaders."""

import json
from pathlib import Path

import pytest

from plugrag.infrastructure.loaders.json_loader import (
    JSONLinesLoader,
    JSONLoader,
)


class TestJSONLoader:
    """Tests for standard JSON ingestion."""

    def test_loads_single_json_object(self, tmp_path: Path) -> None:
        source = tmp_path / "customer.json"
        source.write_text(
            '{"name": "Ayman", "active": true}',
            encoding="utf-8",
        )

        documents = JSONLoader().load(source)

        assert len(documents) == 1
        assert '"name": "Ayman"' in documents[0].content
        assert documents[0].metadata["format"] == "json"
        assert documents[0].metadata["record_index"] == 1
        assert documents[0].metadata["record_count"] == 1
        assert documents[0].metadata["record_type"] == "dict"

    def test_splits_json_array_into_records(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "customers.json"
        source.write_text(
            json.dumps([
                {"name": "Ayman", "city": "Thika"},
                {"name": "Fatima", "city": "Nairobi"},
            ]),
            encoding="utf-8",
        )

        documents = JSONLoader().load(source)

        assert len(documents) == 2
        assert documents[0].metadata["record_index"] == 1
        assert documents[1].metadata["record_index"] == 2
        assert documents[0].metadata["record_count"] == 2
        assert documents[0].document_id != documents[1].document_id

    def test_preserves_nested_json_structure(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "nested.json"
        source.write_text(
            json.dumps({
                "customer": {
                    "name": "Ayman",
                    "location": {"city": "Thika"},
                }
            }),
            encoding="utf-8",
        )

        documents = JSONLoader().load(source)

        assert len(documents) == 1
        assert '"customer"' in documents[0].content
        assert '"location"' in documents[0].content
        assert '"Thika"' in documents[0].content

    def test_preserves_unicode(self, tmp_path: Path) -> None:
        source = tmp_path / "unicode.json"
        source.write_text(
            '{"greeting": "Habari dunia"}',
            encoding="utf-8",
        )

        documents = JSONLoader().load(source)

        assert "Habari dunia" in documents[0].content

    def test_supports_json_utf8_bom(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "bom.json"
        source.write_text(
            '{"status": "ok"}',
            encoding="utf-8-sig",
        )

        documents = JSONLoader().load(source)

        assert len(documents) == 1

    def test_rejects_empty_json(self, tmp_path: Path) -> None:
        source = tmp_path / "empty.json"
        source.write_text("   ", encoding="utf-8")

        with pytest.raises(ValueError, match="empty"):
            JSONLoader().load(source)

    def test_rejects_empty_json_array(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "empty_array.json"
        source.write_text("[]", encoding="utf-8")

        with pytest.raises(ValueError, match="No records"):
            JSONLoader().load(source)

    def test_rejects_malformed_json(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "invalid.json"
        source.write_text('{"name": ', encoding="utf-8")

        with pytest.raises(ValueError, match="Invalid JSON"):
            JSONLoader().load(source)

    def test_rejects_nonstandard_json_constants(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "invalid_constant.json"
        source.write_text('{"value": NaN}', encoding="utf-8")

        with pytest.raises(ValueError, match="Non-standard"):
            JSONLoader().load(source)

    def test_rejects_unsupported_extension(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "data.txt"
        source.write_text("{}", encoding="utf-8")

        with pytest.raises(ValueError, match="extension"):
            JSONLoader().load(source)


class TestJSONLinesLoader:
    """Tests for newline-delimited JSON ingestion."""

    def test_loads_multiple_records(self, tmp_path: Path) -> None:
        source = tmp_path / "events.jsonl"
        source.write_text(
            '{"event": "login"}\n'
            '{"event": "logout"}\n',
            encoding="utf-8",
        )

        documents = JSONLinesLoader().load(source)

        assert len(documents) == 2
        assert '"login"' in documents[0].content
        assert '"logout"' in documents[1].content

    def test_preserves_original_line_numbers(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "events.jsonl"
        source.write_text(
            '{"event": "login"}\n'
            "\n"
            '{"event": "logout"}\n',
            encoding="utf-8",
        )

        documents = JSONLinesLoader().load(source)

        assert documents[0].metadata["line_number"] == 1
        assert documents[1].metadata["line_number"] == 3

    def test_skips_blank_lines(self, tmp_path: Path) -> None:
        source = tmp_path / "blank_lines.jsonl"
        source.write_text(
            "\n"
            '{"id": 1}\n'
            "   \n"
            '{"id": 2}\n',
            encoding="utf-8",
        )

        documents = JSONLinesLoader().load(source)

        assert len(documents) == 2
        assert documents[0].metadata["record_count"] == 2

    def test_preserves_record_order(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "ordered.jsonl"
        source.write_text(
            '{"id": 10}\n'
            '{"id": 20}\n'
            '{"id": 30}\n',
            encoding="utf-8",
        )

        documents = JSONLinesLoader().load(source)

        assert [
            document.metadata["record_index"]
            for document in documents
        ] == [1, 2, 3]

    def test_rejects_malformed_line(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "invalid.jsonl"
        source.write_text(
            '{"id": 1}\n'
            '{"id": }\n',
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="line 2"):
            JSONLinesLoader().load(source)

    def test_rejects_empty_jsonl(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "empty.jsonl"
        source.write_text("\n   \n", encoding="utf-8")

        with pytest.raises(ValueError, match="No records"):
            JSONLinesLoader().load(source)

    def test_rejects_unsupported_extension(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "data.json"
        source.write_text('{"id": 1}', encoding="utf-8")

        with pytest.raises(ValueError, match="extension"):
            JSONLinesLoader().load(source)

    def test_each_record_has_a_unique_document_id(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "records.jsonl"
        source.write_text(
            '{"id": 1}\n'
            '{"id": 2}\n',
            encoding="utf-8",
        )

        documents = JSONLinesLoader().load(source)

        assert documents[0].document_id != documents[1].document_id
