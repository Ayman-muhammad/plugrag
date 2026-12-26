"""Resource-limit tests for the PDF loader."""

from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from plugrag.infrastructure.loaders.pdf_loader import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
    DEFAULT_MAX_PAGES,
    PDFLoader,
)


def create_pdf(
    path: Path,
    pages: list[str],
) -> Path:
    """Generate a PDF fixture containing extractable text."""

    writer = PdfWriter()

    for page_text in pages:
        page = writer.add_blank_page(width=612, height=792)

        escaped_text = (
            page_text
            .replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
        )

        content = (
            "BT\n"
            "/F1 12 Tf\n"
            "72 720 Td\n"
            f"({escaped_text}) Tj\n"
            "ET"
        )

        stream = DecodedStreamObject()
        stream.set_data(content.encode("latin-1"))

        font = DictionaryObject()
        font.update(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )

        font_reference = writer._add_object(font)

        fonts = DictionaryObject()
        fonts.update({NameObject("/F1"): font_reference})

        resources = DictionaryObject()
        resources.update({NameObject("/Font"): fonts})

        page[NameObject("/Resources")] = resources
        page[NameObject("/Contents")] = writer._add_object(stream)

    with path.open("wb") as pdf_file:
        writer.write(pdf_file)

    return path


def test_pdf_loader_uses_bounded_default_limits() -> None:
    loader = PDFLoader()

    assert loader.max_file_size_bytes == DEFAULT_MAX_FILE_SIZE_BYTES
    assert loader.max_pages == DEFAULT_MAX_PAGES


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("max_file_size_bytes", 0),
        ("max_file_size_bytes", -1),
        ("max_file_size_bytes", True),
        ("max_file_size_bytes", 1.5),
        ("max_pages", 0),
        ("max_pages", -1),
        ("max_pages", True),
        ("max_pages", 1.5),
    ],
)
def test_pdf_loader_rejects_invalid_resource_limits(
    argument: str,
    value: float,
) -> None:
    with pytest.raises(ValueError):
        PDFLoader(**{argument: value})


def test_pdf_loader_accepts_custom_resource_limits(
    tmp_path: Path,
) -> None:
    path = create_pdf(
        tmp_path / "custom_limits.pdf",
        ["First page.", "Second page."],
    )

    loader = PDFLoader(
        max_file_size_bytes=1024 * 1024,
        max_pages=2,
    )

    documents = loader.load(path)

    assert len(documents) == 2
    assert loader.max_file_size_bytes == 1024 * 1024
    assert loader.max_pages == 2


def test_pdf_loader_rejects_file_exceeding_size_limit(
    tmp_path: Path,
) -> None:
    path = create_pdf(
        tmp_path / "large.pdf",
        ["PDF content."],
    )

    with pytest.raises(ValueError, match="maximum allowed size"):
        PDFLoader(max_file_size_bytes=1).load(path)


def test_pdf_loader_accepts_file_at_exact_size_limit(
    tmp_path: Path,
) -> None:
    path = create_pdf(
        tmp_path / "exact_size.pdf",
        ["PDF content."],
    )

    file_size = path.stat().st_size

    documents = PDFLoader(
        max_file_size_bytes=file_size,
    ).load(path)

    assert len(documents) == 1
    assert "PDF content." in documents[0].content


def test_pdf_loader_rejects_excessive_page_count(
    tmp_path: Path,
) -> None:
    path = create_pdf(
        tmp_path / "too_many_pages.pdf",
        [
            "First page.",
            "Second page.",
            "Third page.",
        ],
    )

    with pytest.raises(ValueError, match="exceeding the maximum"):
        PDFLoader(max_pages=2).load(path)


def test_pdf_loader_accepts_exact_page_limit(
    tmp_path: Path,
) -> None:
    path = create_pdf(
        tmp_path / "at_page_limit.pdf",
        [
            "First page.",
            "Second page.",
        ],
    )

    documents = PDFLoader(max_pages=2).load(path)

    assert len(documents) == 2
    assert documents[0].metadata["total_pages"] == 2
    assert documents[1].metadata["total_pages"] == 2


def test_pdf_loader_rejects_one_page_over_limit(
    tmp_path: Path,
) -> None:
    path = create_pdf(
        tmp_path / "one_page_over.pdf",
        [
            "First page.",
            "Second page.",
            "Third page.",
        ],
    )

    with pytest.raises(ValueError, match="3 pages"):
        PDFLoader(max_pages=2).load(path)
