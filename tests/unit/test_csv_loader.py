
"""Unit tests for the PlugRAG CSV document loader."""

from pathlib import Path

import pytest

from plugrag.infrastructure.loaders.csv_loader import CSVLoader


class TestCSVLoader:
    """Tests for CSV extraction, validation, and provenance."""

    def test_loads_multiple_rows(self, tmp_path: Path) -> None:
        source = tmp_path / "customers.csv"
        source.write_text(
            "name,city,occupation\n"
            "Ayman,Thika,Software Engineer\n"
            "Fatima,Nairobi,Data Analyst\n",
            encoding="utf-8",
        )

        documents = CSVLoader().load(source)

        assert len(documents) == 2
        assert '"name": "Ayman"' in documents[0].content
        assert '"city": "Nairobi"' in documents[1].content

    def test_preserves_column_names(self, tmp_path: Path) -> None:
        source = tmp_path / "customers.csv"
        source.write_text(
            "customer_name,account_status\n"
            "Ayman,active\n",
            encoding="utf-8",
        )

        document = CSVLoader().load(source)[0]

        assert '"customer_name": "Ayman"' in document.content
        assert '"account_status": "active"' in document.content
        assert document.metadata["columns"] == [
            "customer_name",
            "account_status",
        ]

    def test_preserves_record_order(self, tmp_path: Path) -> None:
        source = tmp_path / "ordered.csv"
        source.write_text(
            "id\n"
            "10\n"
            "20\n"
            "30\n",
            encoding="utf-8",
        )

        documents = CSVLoader().load(source)

        assert [
            document.metadata["record_index"]
            for document in documents
        ] == [1, 2, 3]

    def test_preserves_physical_line_numbers(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "line_numbers.csv"
        source.write_text(
            "name,city\n"
            "Ayman,Thika\n"
            "\n"
            "Fatima,Nairobi\n",
            encoding="utf-8",
        )

        documents = CSVLoader().load(source)

        assert documents[0].metadata["physical_line_number"] == 2
        assert documents[1].metadata["physical_line_number"] == 4

    def test_handles_quoted_commas(self, tmp_path: Path) -> None:
        source = tmp_path / "quoted.csv"
        source.write_text(
            "name,description\n"
            'Ayman,"Engineer, researcher and developer"\n',
            encoding="utf-8",
        )

        documents = CSVLoader().load(source)

        assert len(documents) == 1
        assert (
            "Engineer, researcher and developer"
            in documents[0].content
        )

    def test_handles_multiline_quoted_fields(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "multiline.csv"
        source.write_text(
            "name,description\n"
            'Ayman,"Software engineer\n'
            'interested in AI"\n',
            encoding="utf-8",
        )

        documents = CSVLoader().load(source)

        assert len(documents) == 1
        assert "Software engineer" in documents[0].content
        assert "interested in AI" in documents[0].content

        # reader.line_num reports the physical line where the
        # multiline CSV record ends.
        assert documents[0].metadata["physical_line_number"] == 3

    def test_handles_utf8_bom(self, tmp_path: Path) -> None:
        source = tmp_path / "bom.csv"
        source.write_text(
            "name,city\nAyman,Thika\n",
            encoding="utf-8-sig",
        )

        documents = CSVLoader().load(source)

        assert documents[0].metadata["columns"] == ["name", "city"]

    def test_preserves_unicode(self, tmp_path: Path) -> None:
        source = tmp_path / "unicode.csv"
        source.write_text(
            "name,greeting\n"
            "Ayman,Habari dunia\n"
            "Fatima,こんにちは\n",
            encoding="utf-8",
        )

        documents = CSVLoader().load(source)

        assert "Habari dunia" in documents[0].content
        assert "こんにちは" in documents[1].content

    def test_skips_blank_rows(self, tmp_path: Path) -> None:
        source = tmp_path / "blank_rows.csv"
        source.write_text(
            "name,city\n"
            "Ayman,Thika\n"
            ",  \n"
            "Fatima,Nairobi\n",
            encoding="utf-8",
        )

        documents = CSVLoader().load(source)

        assert len(documents) == 2
        assert documents[0].metadata["record_count"] == 2

    def test_preserves_empty_cells_in_nonempty_rows(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "empty_cells.csv"
        source.write_text(
            "name,city,occupation\n"
            "Ayman,Thika,\n",
            encoding="utf-8",
        )

        document = CSVLoader().load(source)[0]

        assert '"occupation": ""' in document.content

    def test_trims_header_whitespace(self, tmp_path: Path) -> None:
        source = tmp_path / "whitespace.csv"
        source.write_text(
            " name , city \n"
            "Ayman,Thika\n",
            encoding="utf-8",
        )

        document = CSVLoader().load(source)[0]

        assert document.metadata["columns"] == ["name", "city"]
        assert '"name": "Ayman"' in document.content

    def test_rejects_duplicate_headers(self, tmp_path: Path) -> None:
        source = tmp_path / "duplicate_headers.csv"
        source.write_text(
            "name,Name\n"
            "Ayman,Ayvex\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="duplicate"):
            CSVLoader().load(source)

    def test_rejects_empty_headers(self, tmp_path: Path) -> None:
        source = tmp_path / "empty_header.csv"
        source.write_text(
            "name,,city\n"
            "Ayman,unknown,Thika\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="empty column"):
            CSVLoader().load(source)

    def test_rejects_inconsistent_column_count(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "inconsistent.csv"
        source.write_text(
            "name,city\n"
            "Ayman,Thika\n"
            "Fatima,Nairobi,Kenya\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="inconsistent"):
            CSVLoader().load(source)

    def test_rejects_malformed_quoted_field(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "malformed.csv"
        source.write_text(
            "name,description\n"
            'Ayman,"unterminated description\n',
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="Malformed CSV"):
            CSVLoader().load(source)

    def test_rejects_header_only_file(self, tmp_path: Path) -> None:
        source = tmp_path / "header_only.csv"
        source.write_text("name,city\n", encoding="utf-8")

        with pytest.raises(ValueError, match="No data records"):
            CSVLoader().load(source)

    def test_rejects_empty_file(self, tmp_path: Path) -> None:
        source = tmp_path / "empty.csv"
        source.write_text("", encoding="utf-8")

        with pytest.raises(ValueError, match="header row"):
            CSVLoader().load(source)

    def test_rejects_wrong_extension(self, tmp_path: Path) -> None:
        source = tmp_path / "data.txt"
        source.write_text("name\nAyman\n", encoding="utf-8")

        with pytest.raises(ValueError, match="extension"):
            CSVLoader().load(source)

    def test_rejects_file_exceeding_size_limit(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "large.csv"
        source.write_text(
            "name\nAyman\n",
            encoding="utf-8",
        )

        loader = CSVLoader(max_file_size_bytes=5)

        with pytest.raises(ValueError, match="maximum"):
            loader.load(source)

    def test_rejects_field_exceeding_size_limit(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "large_field.csv"
        source.write_text(
            "name\n"
            "Ayman Muhammad\n",
            encoding="utf-8",
        )

        loader = CSVLoader(max_field_size_chars=5)

        with pytest.raises(ValueError, match="field exceeding"):
            loader.load(source)

    def test_rejects_excessive_record_count(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "many_records.csv"
        source.write_text(
            "id\n1\n2\n3\n",
            encoding="utf-8",
        )

        loader = CSVLoader(max_records=2)

        with pytest.raises(ValueError, match="maximum record count"):
            loader.load(source)

    def test_rejects_invalid_configuration(self) -> None:
        with pytest.raises(ValueError, match="delimiter"):
            CSVLoader(delimiter="::")

        with pytest.raises(ValueError, match="positive integer"):
            CSVLoader(max_records=0)

        with pytest.raises(ValueError, match="positive integer"):
            CSVLoader(max_file_size_bytes=-1)

        with pytest.raises(ValueError, match="positive integer"):
            CSVLoader(max_field_size_chars=True)

    def test_each_record_has_a_unique_document_id(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "unique_ids.csv"
        source.write_text(
            "id\n1\n2\n",
            encoding="utf-8",
        )

        documents = CSVLoader().load(source)

        assert documents[0].document_id != documents[1].document_id

    def test_preserves_total_record_count(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "record_count.csv"
        source.write_text(
            "id\n1\n2\n3\n",
            encoding="utf-8",
        )

        documents = CSVLoader().load(source)

        assert all(
            document.metadata["record_count"] == 3
            for document in documents
        )

    def test_records_csv_format_metadata(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "metadata.csv"
        source.write_text(
            "name,city\nAyman,Thika\n",
            encoding="utf-8",
        )

        document = CSVLoader().load(source)[0]

        assert document.metadata["format"] == "csv"
        assert document.metadata["record_type"] == "csv_row"
        assert document.metadata["column_count"] == 2
        assert document.metadata["record_index"] == 1

    def test_supports_custom_delimiter(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "semicolon.csv"
        source.write_text(
            "name;city\nAyman;Thika\n",
            encoding="utf-8",
        )

        documents = CSVLoader(delimiter=";").load(source)

        assert len(documents) == 1
        assert '"city": "Thika"' in documents[0].content
