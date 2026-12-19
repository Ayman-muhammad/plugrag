
"""Comprehensive unit tests for the YAML document loader."""

import json
from datetime import date
from pathlib import Path

import pytest

from plugrag.infrastructure.loaders.yaml_loader import YAMLLoader


class TestYAMLLoader:
    """Tests for YAML document ingestion."""

    def test_loads_single_yaml_mapping(self, tmp_path: Path) -> None:
        source = tmp_path / "customer.yaml"
        source.write_text(
            "name: Ayman\nactive: true\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)

        assert len(documents) == 1
        data = json.loads(documents[0].content)

        assert data["name"] == "Ayman"
        assert data["active"] is True
        assert documents[0].metadata["format"] == "yaml"
        assert documents[0].metadata["record_type"] == "yaml_document"
        assert documents[0].metadata["document_index"] == 1
        assert documents[0].metadata["document_count"] == 1

    def test_supports_yml_extension(self, tmp_path: Path) -> None:
        source = tmp_path / "settings.yml"
        source.write_text("enabled: true\n", encoding="utf-8")

        documents = YAMLLoader().load(source)

        assert len(documents) == 1
        assert documents[0].metadata["file_extension"] == ".yml"

    def test_loads_multiple_yaml_documents(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "multiple.yaml"
        source.write_text(
            "name: Ayman\nrole: engineer\n"
            "---\n"
            "name: Fatima\nrole: analyst\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)

        assert len(documents) == 2
        assert json.loads(documents[0].content)["name"] == "Ayman"
        assert json.loads(documents[1].content)["name"] == "Fatima"

    def test_preserves_document_order(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "ordered.yaml"
        source.write_text(
            "id: 10\n"
            "---\n"
            "id: 20\n"
            "---\n"
            "id: 30\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)

        assert [
            json.loads(document.content)["id"]
            for document in documents
        ] == [10, 20, 30]

    def test_preserves_nested_mappings(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "nested.yaml"
        source.write_text(
            "customer:\n"
            "  name: Ayman\n"
            "  location:\n"
            "    city: Thika\n"
            "    country: Kenya\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)
        data = json.loads(documents[0].content)

        assert data["customer"]["location"]["city"] == "Thika"
        assert data["customer"]["location"]["country"] == "Kenya"

    def test_preserves_nested_sequences(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "nested_list.yaml"
        source.write_text(
            "teams:\n"
            "  - name: engineering\n"
            "    members:\n"
            "      - Ayman\n"
            "      - Fatima\n"
            "  - name: research\n"
            "    members:\n"
            "      - Omar\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)
        data = json.loads(documents[0].content)

        assert data["teams"][0]["members"] == ["Ayman", "Fatima"]
        assert data["teams"][1]["members"] == ["Omar"]

    def test_loads_root_level_sequence(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "items.yaml"
        source.write_text(
            "- Python\n"
            "- Kotlin\n"
            "- JavaScript\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)

        assert json.loads(documents[0].content) == [
            "Python",
            "Kotlin",
            "JavaScript",
        ]
        assert documents[0].metadata["root_type"] == "list"

    def test_loads_root_level_scalar(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "scalar.yaml"
        source.write_text("hello world\n", encoding="utf-8")

        documents = YAMLLoader().load(source)

        assert json.loads(documents[0].content) == "hello world"
        assert documents[0].metadata["root_type"] == "str"

    def test_preserves_null_value(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "null.yaml"
        source.write_text("value: null\n", encoding="utf-8")

        documents = YAMLLoader().load(source)

        assert json.loads(documents[0].content)["value"] is None

    def test_preserves_boolean_and_numeric_types(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "types.yaml"
        source.write_text(
            "enabled: true\n"
            "disabled: false\n"
            "count: 42\n"
            "price: 19.95\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)
        data = json.loads(documents[0].content)

        assert data["enabled"] is True
        assert data["disabled"] is False
        assert data["count"] == 42
        assert data["price"] == pytest.approx(19.95)

    def test_preserves_unicode(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "unicode.yaml"
        source.write_text(
            "greeting: Habari dunia\n"
            "arabic: مرحباً بالعالم\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)

        assert "Habari dunia" in documents[0].content
        assert "مرحباً بالعالم" in documents[0].content

    def test_supports_utf8_bom(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "bom.yaml"
        source.write_text(
            "status: ready\n",
            encoding="utf-8-sig",
        )

        documents = YAMLLoader().load(source)

        assert json.loads(documents[0].content)["status"] == "ready"

    def test_normalizes_date_values(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "dates.yaml"
        source.write_text(
            "created: 2026-12-19\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)
        data = json.loads(documents[0].content)

        assert data["created"] == date(2026, 12, 19).isoformat()

    def test_normalizes_datetime_values(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "datetime.yaml"
        source.write_text(
            "created: 2026-12-19T10:30:00Z\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)
        data = json.loads(documents[0].content)

        assert data["created"].startswith("2026-12-19T10:30:00")

    def test_preserves_yaml_aliases(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "aliases.yaml"
        source.write_text(
            "defaults: &defaults\n"
            "  retries: 3\n"
            "  enabled: true\n"
            "service:\n"
            "  <<: *defaults\n"
            "  name: api\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)
        data = json.loads(documents[0].content)

        assert data["service"]["retries"] == 3
        assert data["service"]["enabled"] is True
        assert data["service"]["name"] == "api"

    def test_rejects_duplicate_mapping_keys(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "duplicate.yaml"
        source.write_text(
            "name: Ayman\n"
            "name: Fatima\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="Duplicate mapping key"):
            YAMLLoader().load(source)

    def test_rejects_nested_duplicate_mapping_keys(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "nested_duplicate.yaml"
        source.write_text(
            "customer:\n"
            "  name: Ayman\n"
            "  name: Fatima\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="Duplicate mapping key"):
            YAMLLoader().load(source)

    def test_rejects_non_string_mapping_keys(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "numeric_key.yaml"
        source.write_text(
            "1: numeric key\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="Mapping keys must be strings"):
            YAMLLoader().load(source)

    def test_rejects_malformed_yaml(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "invalid.yaml"
        source.write_text(
            "name: Ayman\n"
            "  invalid_indentation: true\n"
            "    another: value\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="Invalid YAML"):
            YAMLLoader().load(source)

    def test_rejects_unsafe_python_object_tags(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "unsafe.yaml"
        source.write_text(
            "value: !!python/object/apply:os.system ['echo unsafe']\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="Invalid YAML"):
            YAMLLoader().load(source)

    def test_rejects_recursive_aliases(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "recursive.yaml"
        source.write_text(
            "recursive: &recursive\n"
            "  - *recursive\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="cyclic alias"):
            YAMLLoader().load(source)

    def test_rejects_non_finite_float_values(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "non_finite.yaml"
        source.write_text(
            "value: .nan\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="non-finite"):
            YAMLLoader().load(source)

    def test_rejects_unsupported_yaml_values(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "unsupported.yaml"
        source.write_text(
            "values: !!set\n"
            "  ? alpha\n"
            "  ? beta\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="unsupported value type"):
            YAMLLoader().load(source)

    def test_empty_yaml_document_becomes_null(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "empty_document.yaml"
        source.write_text(
            "---\n"
            "name: Ayman\n"
            "---\n"
            "---\n"
            "name: Fatima\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)

        assert len(documents) == 3
        assert json.loads(documents[1].content) is None
        assert documents[1].metadata["root_type"] == "null"

    def test_rejects_whitespace_only_file(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "empty.yaml"
        source.write_text("   \n\n", encoding="utf-8")

        with pytest.raises(ValueError, match="empty"):
            YAMLLoader().load(source)

    def test_rejects_missing_file(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "missing.yaml"

        with pytest.raises(FileNotFoundError):
            YAMLLoader().load(source)

    def test_rejects_unsupported_extension(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "data.txt"
        source.write_text("name: Ayman\n", encoding="utf-8")

        with pytest.raises(ValueError, match="extension"):
            YAMLLoader().load(source)

    def test_rejects_invalid_utf8(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "invalid_encoding.yaml"
        source.write_bytes(b"\xff\xfe\xfa")

        with pytest.raises(ValueError, match="UTF-8"):
            YAMLLoader().load(source)

    def test_enforces_file_size_limit(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "large.yaml"
        source.write_text("name: Ayman\n", encoding="utf-8")

        loader = YAMLLoader(max_file_size_bytes=5)

        with pytest.raises(ValueError, match="maximum"):
            loader.load(source)

    def test_enforces_document_count_limit(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "many.yaml"
        source.write_text(
            "id: 1\n"
            "---\n"
            "id: 2\n",
            encoding="utf-8",
        )

        loader = YAMLLoader(max_documents=1)

        with pytest.raises(ValueError, match="document count"):
            loader.load(source)

    def test_adds_total_document_count_to_metadata(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "count.yaml"
        source.write_text(
            "id: 1\n"
            "---\n"
            "id: 2\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)

        assert len(documents) == 2

        assert [
            document.metadata["document_count"]
            for document in documents
        ] == [2, 2]

    def test_preserves_document_indices(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "indices.yaml"
        source.write_text(
            "id: 1\n"
            "---\n"
            "id: 2\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)

        assert [
            document.metadata["yaml_document_index"]
            for document in documents
        ] == [1, 2]

    def test_generates_unique_document_ids(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "unique.yaml"
        source.write_text(
            "id: 1\n"
            "---\n"
            "id: 2\n",
            encoding="utf-8",
        )

        documents = YAMLLoader().load(source)

        assert documents[0].document_id != documents[1].document_id

    def test_document_ids_are_deterministic(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "deterministic.yaml"
        source.write_text(
            "id: 1\n"
            "---\n"
            "id: 2\n",
            encoding="utf-8",
        )

        first_run = YAMLLoader().load(source)
        second_run = YAMLLoader().load(source)

        assert [
            document.document_id for document in first_run
        ] == [
            document.document_id for document in second_run
        ]

    @pytest.mark.parametrize(
        ("configuration", "value"),
        [
            ("max_file_size_bytes", 0),
            ("max_file_size_bytes", -1),
            ("max_file_size_bytes", True),
            ("max_documents", 0),
            ("max_documents", -1),
            ("max_documents", False),
            ("max_documents", 1.5),
        ],
    )
    def test_rejects_invalid_configuration(
        self,
        configuration: str,
        value: object,
    ) -> None:
        with pytest.raises(ValueError, match="positive integer"):
            YAMLLoader(**{configuration: value})
