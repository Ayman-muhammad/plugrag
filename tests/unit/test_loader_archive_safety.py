"""Tests for ZIP-based document loader archive safety."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

import pytest

from plugrag.infrastructure.loaders._utils import validate_zip_archive


def create_archive(
    path: Path,
    entries: dict[str, str],
    *,
    compression: int = ZIP_STORED,
) -> Path:
    """Create a ZIP archive containing the supplied text entries."""

    with ZipFile(path, "w", compression=compression) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)

    return path


def test_accepts_archive_within_resource_limits(tmp_path: Path) -> None:
    path = create_archive(
        tmp_path / "valid.docx",
        {
            "word/document.xml": "<document>Hello</document>",
            "word/styles.xml": "<styles/>",
        },
    )

    validate_zip_archive(path)


def test_rejects_non_zip_file(tmp_path: Path) -> None:
    path = tmp_path / "invalid.docx"
    path.write_text("Not a ZIP archive.", encoding="utf-8")

    with pytest.raises(BadZipFile):
        validate_zip_archive(path)


def test_rejects_archive_exceeding_compressed_size_limit(
    tmp_path: Path,
) -> None:
    path = create_archive(
        tmp_path / "large.docx",
        {"document.xml": "small"},
    )

    with pytest.raises(ValueError, match="maximum permitted size"):
        validate_zip_archive(path, max_archive_size_bytes=1)


def test_rejects_archive_exceeding_entry_count_limit(
    tmp_path: Path,
) -> None:
    path = create_archive(
        tmp_path / "many_entries.docx",
        {
            "one.xml": "1",
            "two.xml": "2",
            "three.xml": "3",
        },
    )

    with pytest.raises(ValueError, match="maximum permitted count"):
        validate_zip_archive(path, max_entries=2)


def test_rejects_entry_exceeding_uncompressed_size_limit(
    tmp_path: Path,
) -> None:
    path = create_archive(
        tmp_path / "large_entry.docx",
        {"document.xml": "A" * 100},
    )

    with pytest.raises(ValueError, match="entry larger than"):
        validate_zip_archive(path, max_entry_size_bytes=50)


def test_rejects_total_uncompressed_size_limit(
    tmp_path: Path,
) -> None:
    path = create_archive(
        tmp_path / "large_total.docx",
        {
            "one.xml": "A" * 40,
            "two.xml": "B" * 40,
        },
    )

    with pytest.raises(ValueError, match="total uncompressed size"):
        validate_zip_archive(
            path,
            max_total_uncompressed_size_bytes=70,
        )


def test_rejects_excessive_compression_ratio(
    tmp_path: Path,
) -> None:
    path = create_archive(
        tmp_path / "high_ratio.docx",
        {"document.xml": "A" * 100_000},
        compression=ZIP_DEFLATED,
    )

    with pytest.raises(ValueError, match="compression ratio"):
        validate_zip_archive(
            path,
            max_compression_ratio=2,
        )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("max_archive_size_bytes", 0),
        ("max_archive_size_bytes", -1),
        ("max_archive_size_bytes", True),
        ("max_entries", 0),
        ("max_entries", False),
        ("max_total_uncompressed_size_bytes", -1),
        ("max_entry_size_bytes", 0),
    ],
)
def test_rejects_invalid_integer_limits(
    tmp_path: Path,
    name: str,
    value: object,
) -> None:
    path = create_archive(
        tmp_path / "valid.docx",
        {"document.xml": "content"},
    )

    with pytest.raises(ValueError, match=name):
        validate_zip_archive(path, **{name: value})


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        True,
        float("inf"),
        float("nan"),
    ],
)
def test_rejects_invalid_compression_ratio_limit(
    tmp_path: Path,
    value: object,
) -> None:
    path = create_archive(
        tmp_path / "valid.docx",
        {"document.xml": "content"},
    )

    with pytest.raises(ValueError, match="max_compression_ratio"):
        validate_zip_archive(path, max_compression_ratio=value)
