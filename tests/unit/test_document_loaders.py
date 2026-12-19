
"""
Unit tests for PlugRAG's document loaders.

Tests use temporary files and dynamically generated documents. They do
not depend on external documents or modify project sample data.

Supported formats covered:
    - TXT
    - Markdown
    - HTML
    - XML
    - RTF
    - PDF
    - DOCX
    - PPTX
    - JSON
    - JSONL
    - CSV
    - XLSX
    - YAML

The tests also verify:
    - File validation.
    - Document metadata.
    - Stable and unique document identifiers.
    - Page-level and slide-level provenance.
    - Default loader registry configuration.
    - Correct loader resolution for supported extensions.
"""

from pathlib import Path

import pytest
from docx import Document as WordDocument
from pptx import Presentation
from pptx.util import Inches
from pypdf import PdfWriter

from plugrag.application.ingestion import (
    build_default_loader_registry,
)
from plugrag.domain.models import Document
from plugrag.infrastructure.loaders import (
    CSVLoader,
    DOCXLoader,
    HTMLLoader,
    JSONLinesLoader,
    JSONLoader,
    MarkdownLoader,
    PDFLoader,
    PPTXLoader,
    RTFLoader,
    TextFileLoader,
    XLSXLoader,
    XMLLoader,
    YAMLLoader,
)

# ===========================================================================
# Test document generation helpers
# ===========================================================================


def create_pdf(
    path: Path,
    pages: list[str],
    *,
    encrypt: bool = False,
) -> Path:
    """
    Generate a small PDF fixture for loader testing.

    Each page contains a minimal PDF text stream. This avoids requiring
    a separate PDF-generation dependency.

    Args:
        path: Destination PDF path.
        pages: Text content for each page.
        encrypt: Whether to encrypt the generated PDF.

    Returns:
        The generated PDF path.
    """

    from pypdf.generic import (
        DecodedStreamObject,
        DictionaryObject,
        NameObject,
    )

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

    if encrypt:
        writer.encrypt("plugrag-test-password")

    with path.open("wb") as pdf_file:
        writer.write(pdf_file)

    return path


def create_docx(
    path: Path,
    *,
    include_content: bool = True,
) -> Path:
    """
    Generate a Word document fixture containing headings, paragraphs,
    and a table.

    Args:
        path: Destination DOCX path.
        include_content: Whether to add readable content.

    Returns:
        The generated DOCX path.
    """

    document = WordDocument()

    if include_content:
        document.add_heading("PlugRAG Architecture", level=1)

        document.add_paragraph(
            "PlugRAG is a modular retrieval augmented generation platform."
        )

        document.add_heading("Core Components", level=2)

        document.add_paragraph(
            "The ingestion pipeline extracts information from documents."
        )

        table = document.add_table(rows=2, cols=2)
        table.style = "Table Grid"

        table.cell(0, 0).text = "Component"
        table.cell(0, 1).text = "Responsibility"

        table.cell(1, 0).text = "Ingestion"
        table.cell(1, 1).text = "Document extraction"

    document.save(path)

    return path


def create_pptx(
    path: Path,
    slides: list[dict[str, object]],
) -> Path:
    """
    Generate a PowerPoint presentation fixture.

    Each slide can contain a title, body text, and an optional table.

    Args:
        path: Destination PPTX path.
        slides: Slide configuration dictionaries.

    Returns:
        The generated PPTX path.
    """

    presentation = Presentation()

    for slide_data in slides:
        slide = presentation.slides.add_slide(
            presentation.slide_layouts[6]
        )

        title = str(slide_data.get("title", ""))
        body = str(slide_data.get("body", ""))

        if title:
            title_box = slide.shapes.add_textbox(
                Inches(0.5),
                Inches(0.3),
                Inches(9),
                Inches(0.8),
            )
            title_box.text_frame.text = title

        if body:
            body_box = slide.shapes.add_textbox(
                Inches(0.5),
                Inches(1.5),
                Inches(9),
                Inches(2),
            )
            body_box.text_frame.text = body

        table_data = slide_data.get("table")

        if isinstance(table_data, list) and table_data:
            row_count = len(table_data)
            column_count = len(table_data[0])

            table_shape = slide.shapes.add_table(
                row_count,
                column_count,
                Inches(0.5),
                Inches(4),
                Inches(8),
                Inches(2),
            )

            table = table_shape.table

            for row_index, row_values in enumerate(table_data):
                for column_index, value in enumerate(row_values):
                    table.cell(row_index, column_index).text = str(value)

    presentation.save(path)

    return path


# ===========================================================================
# Plain text loader tests
# ===========================================================================


def test_text_loader_extracts_content(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("PlugRAG document ingestion.", encoding="utf-8")

    documents = TextFileLoader().load(path)

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert documents[0].content == "PlugRAG document ingestion."
    assert documents[0].source == "notes.txt"
    assert documents[0].metadata["format"] == "txt"


def test_text_loader_supports_utf8_bom(tmp_path: Path) -> None:
    path = tmp_path / "bom.txt"
    path.write_text("\ufeffHello PlugRAG", encoding="utf-8")

    documents = TextFileLoader().load(path)

    assert documents[0].content == "Hello PlugRAG"


def test_text_loader_rejects_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No extractable text"):
        TextFileLoader().load(path)


def test_text_loader_rejects_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        TextFileLoader().load(path)


def test_text_loader_rejects_unsupported_extension(
    tmp_path: Path,
) -> None:
    path = tmp_path / "notes.pdf"
    path.write_text("Not a PDF", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported extension"):
        TextFileLoader().load(path)


# ===========================================================================
# Markdown loader tests
# ===========================================================================


def test_markdown_loader_preserves_structure(
    tmp_path: Path,
) -> None:
    content = "# PlugRAG\n\n## Architecture\n\n- Ingestion\n- Retrieval"

    path = tmp_path / "architecture.md"
    path.write_text(content, encoding="utf-8")

    documents = MarkdownLoader().load(path)

    assert documents[0].content == content
    assert "## Architecture" in documents[0].content
    assert documents[0].metadata["format"] == "markdown"


def test_markdown_loader_supports_markdown_extension(
    tmp_path: Path,
) -> None:
    path = tmp_path / "notes.markdown"
    path.write_text("# Notes", encoding="utf-8")

    documents = MarkdownLoader().load(path)

    assert documents[0].content == "# Notes"


# ===========================================================================
# HTML loader tests
# ===========================================================================


def test_html_loader_extracts_readable_text(
    tmp_path: Path,
) -> None:
    html = """
    <html>
        <head>
            <title>PlugRAG Documentation</title>
            <style>body { color: red; }</style>
        </head>
        <body>
            <h1>PlugRAG</h1>
            <p>Document ingestion platform.</p>
            <script>alert("ignore me");</script>
        </body>
    </html>
    """

    path = tmp_path / "documentation.html"
    path.write_text(html, encoding="utf-8")

    documents = HTMLLoader().load(path)

    content = documents[0].content

    assert "PlugRAG" in content
    assert "Document ingestion platform." in content
    assert "alert" not in content
    assert "color: red" not in content
    assert documents[0].metadata["title"] == "PlugRAG Documentation"


def test_html_loader_supports_htm_extension(
    tmp_path: Path,
) -> None:
    path = tmp_path / "page.htm"
    path.write_text("<html><body>Hello</body></html>", encoding="utf-8")

    documents = HTMLLoader().load(path)

    assert documents[0].content == "Hello"


# ===========================================================================
# XML loader tests
# ===========================================================================


def test_xml_loader_extracts_text_and_root_metadata(
    tmp_path: Path,
) -> None:
    xml = """
    <knowledge>
        <title>PlugRAG</title>
        <description>Document ingestion platform</description>
    </knowledge>
    """

    path = tmp_path / "knowledge.xml"
    path.write_text(xml, encoding="utf-8")

    documents = XMLLoader().load(path)

    assert len(documents) == 1
    assert "PlugRAG" in documents[0].content
    assert "Document ingestion platform" in documents[0].content
    assert documents[0].metadata["root_element"] == "knowledge"


def test_xml_loader_rejects_malformed_xml(
    tmp_path: Path,
) -> None:
    path = tmp_path / "malformed.xml"
    path.write_text("<knowledge><title>Broken</knowledge>", encoding="utf-8")

    with pytest.raises(ValueError, match="Malformed XML"):
        XMLLoader().load(path)


# ===========================================================================
# RTF loader tests
# ===========================================================================


def test_rtf_loader_extracts_text(tmp_path: Path) -> None:
    rtf = r"{\rtf1\ansi Hello \b PlugRAG\b0 document.}"

    path = tmp_path / "notes.rtf"
    path.write_text(rtf, encoding="utf-8")

    documents = RTFLoader().load(path)

    assert len(documents) == 1
    assert "Hello" in documents[0].content
    assert "PlugRAG" in documents[0].content
    assert documents[0].metadata["format"] == "rtf"


# ===========================================================================
# PDF loader tests
# ===========================================================================


def test_pdf_loader_extracts_single_page(
    tmp_path: Path,
) -> None:
    path = create_pdf(
        tmp_path / "single_page.pdf",
        ["PlugRAG PDF ingestion."],
    )

    documents = PDFLoader().load(path)

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert "PlugRAG PDF ingestion." in documents[0].content
    assert documents[0].source == "single_page.pdf"
    assert documents[0].metadata["format"] == "pdf"


def test_pdf_loader_extracts_multiple_pages(
    tmp_path: Path,
) -> None:
    path = create_pdf(
        tmp_path / "multi_page.pdf",
        [
            "First page content.",
            "Second page content.",
            "Third page content.",
        ],
    )

    documents = PDFLoader().load(path)

    assert len(documents) == 3
    assert "First page content." in documents[0].content
    assert "Second page content." in documents[1].content
    assert "Third page content." in documents[2].content


def test_pdf_loader_preserves_page_metadata(
    tmp_path: Path,
) -> None:
    path = create_pdf(
        tmp_path / "metadata.pdf",
        ["Page one.", "Page two."],
    )

    documents = PDFLoader().load(path)

    assert documents[0].metadata["page_number"] == 1
    assert documents[0].metadata["total_pages"] == 2
    assert documents[1].metadata["page_number"] == 2
    assert documents[1].metadata["total_pages"] == 2


def test_pdf_loader_creates_unique_page_document_ids(
    tmp_path: Path,
) -> None:
    path = create_pdf(
        tmp_path / "unique_pages.pdf",
        ["First page.", "Second page."],
    )

    documents = PDFLoader().load(path)

    document_ids = [document.document_id for document in documents]

    assert len(document_ids) == len(set(document_ids))


def test_pdf_loader_skips_pages_without_extractable_text(
    tmp_path: Path,
) -> None:
    path = create_pdf(
        tmp_path / "mixed_pages.pdf",
        [
            "Readable first page.",
            "",
            "Readable third page.",
        ],
    )

    documents = PDFLoader().load(path)

    assert len(documents) == 2
    assert documents[0].metadata["page_number"] == 1
    assert documents[1].metadata["page_number"] == 3
    assert documents[0].metadata["total_pages"] == 3
    assert documents[1].metadata["total_pages"] == 3


def test_pdf_loader_rejects_pdf_without_extractable_text(
    tmp_path: Path,
) -> None:
    path = create_pdf(
        tmp_path / "image_only.pdf",
        [""],
    )

    with pytest.raises(ValueError, match="No extractable text"):
        PDFLoader().load(path)


def test_pdf_loader_rejects_encrypted_pdf(
    tmp_path: Path,
) -> None:
    path = create_pdf(
        tmp_path / "encrypted.pdf",
        ["Protected content."],
        encrypt=True,
    )

    with pytest.raises(ValueError, match="Encrypted PDF"):
        PDFLoader().load(path)


def test_pdf_loader_rejects_malformed_pdf(
    tmp_path: Path,
) -> None:
    path = tmp_path / "broken.pdf"
    path.write_text("This is not a valid PDF.", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid or corrupted PDF"):
        PDFLoader().load(path)


# ===========================================================================
# DOCX loader tests
# ===========================================================================


def test_docx_loader_extracts_paragraphs_and_headings(
    tmp_path: Path,
) -> None:
    path = create_docx(tmp_path / "architecture.docx")

    documents = DOCXLoader().load(path)

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert "# PlugRAG Architecture" in documents[0].content
    assert "## Core Components" in documents[0].content
    assert "modular retrieval augmented generation platform" in (
        documents[0].content
    )
    assert documents[0].metadata["format"] == "docx"


def test_docx_loader_extracts_tables(
    tmp_path: Path,
) -> None:
    path = create_docx(tmp_path / "tables.docx")

    documents = DOCXLoader().load(path)

    assert "| Component | Responsibility |" in documents[0].content
    assert "| Ingestion | Document extraction |" in documents[0].content
    assert documents[0].metadata["table_count"] == 1


def test_docx_loader_preserves_structure_metadata(
    tmp_path: Path,
) -> None:
    path = create_docx(tmp_path / "metadata.docx")

    documents = DOCXLoader().load(path)
    metadata = documents[0].metadata

    assert metadata["paragraph_count"] >= 4
    assert metadata["heading_count"] == 2
    assert metadata["table_count"] == 1


def test_docx_loader_rejects_empty_document(
    tmp_path: Path,
) -> None:
    path = create_docx(
        tmp_path / "empty.docx",
        include_content=False,
    )

    with pytest.raises(ValueError, match="No extractable text"):
        DOCXLoader().load(path)


def test_docx_loader_rejects_malformed_document(
    tmp_path: Path,
) -> None:
    path = tmp_path / "broken.docx"
    path.write_text("This is not a valid DOCX file.", encoding="utf-8")

    with pytest.raises(ValueError, match="Unable to read DOCX"):
        DOCXLoader().load(path)


def test_docx_loader_rejects_unsupported_extension(
    tmp_path: Path,
) -> None:
    path = tmp_path / "document.doc"
    path.write_text("Unsupported legacy Word file.", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported extension"):
        DOCXLoader().load(path)


# ===========================================================================
# PPTX loader tests
# ===========================================================================


def test_pptx_loader_extracts_slide_content(
    tmp_path: Path,
) -> None:
    path = create_pptx(
        tmp_path / "presentation.pptx",
        [
            {
                "title": "Introduction",
                "body": "PlugRAG is a modular RAG platform.",
            }
        ],
    )

    documents = PPTXLoader().load(path)

    assert len(documents) == 1
    assert isinstance(documents[0], Document)
    assert "Introduction" in documents[0].content
    assert "modular RAG platform" in documents[0].content
    assert documents[0].metadata["format"] == "pptx"


def test_pptx_loader_extracts_multiple_slides(
    tmp_path: Path,
) -> None:
    path = create_pptx(
        tmp_path / "multi_slide.pptx",
        [
            {"title": "Introduction", "body": "First slide content."},
            {"title": "Architecture", "body": "Second slide content."},
            {"title": "Conclusion", "body": "Third slide content."},
        ],
    )

    documents = PPTXLoader().load(path)

    assert len(documents) == 3
    assert "First slide content." in documents[0].content
    assert "Second slide content." in documents[1].content
    assert "Third slide content." in documents[2].content


def test_pptx_loader_preserves_slide_metadata(
    tmp_path: Path,
) -> None:
    path = create_pptx(
        tmp_path / "slide_metadata.pptx",
        [
            {"title": "First Slide", "body": "First content."},
            {"title": "Second Slide", "body": "Second content."},
        ],
    )

    documents = PPTXLoader().load(path)

    assert documents[0].metadata["slide_number"] == 1
    assert documents[0].metadata["total_slides"] == 2
    assert documents[0].metadata["slide_title"] == "First Slide"

    assert documents[1].metadata["slide_number"] == 2
    assert documents[1].metadata["total_slides"] == 2
    assert documents[1].metadata["slide_title"] == "Second Slide"


def test_pptx_loader_extracts_tables(
    tmp_path: Path,
) -> None:
    path = create_pptx(
        tmp_path / "table_presentation.pptx",
        [
            {
                "title": "Components",
                "body": "System responsibilities.",
                "table": [
                    ["Component", "Responsibility"],
                    ["Ingestion", "Extract documents"],
                ],
            }
        ],
    )

    documents = PPTXLoader().load(path)

    assert "| Component | Responsibility |" in documents[0].content
    assert "| Ingestion | Extract documents |" in documents[0].content


def test_pptx_loader_skips_blank_slides_and_preserves_numbers(
    tmp_path: Path,
) -> None:
    path = create_pptx(
        tmp_path / "blank_slide.pptx",
        [
            {"title": "First", "body": "First slide."},
            {},
            {"title": "Third", "body": "Third slide."},
        ],
    )

    documents = PPTXLoader().load(path)

    assert len(documents) == 2
    assert documents[0].metadata["slide_number"] == 1
    assert documents[1].metadata["slide_number"] == 3
    assert documents[0].metadata["total_slides"] == 3
    assert documents[1].metadata["total_slides"] == 3


def test_pptx_loader_creates_unique_slide_document_ids(
    tmp_path: Path,
) -> None:
    path = create_pptx(
        tmp_path / "unique_slides.pptx",
        [
            {"title": "First", "body": "First content."},
            {"title": "Second", "body": "Second content."},
        ],
    )

    documents = PPTXLoader().load(path)

    document_ids = [document.document_id for document in documents]

    assert len(document_ids) == len(set(document_ids))


def test_pptx_loader_rejects_empty_presentation(
    tmp_path: Path,
) -> None:
    path = create_pptx(
        tmp_path / "empty.pptx",
        [],
    )

    with pytest.raises(ValueError, match="No extractable text"):
        PPTXLoader().load(path)


def test_pptx_loader_rejects_malformed_presentation(
    tmp_path: Path,
) -> None:
    path = tmp_path / "broken.pptx"
    path.write_text("This is not a valid PPTX file.", encoding="utf-8")

    with pytest.raises(ValueError, match="Unable to read PPTX"):
        PPTXLoader().load(path)


# ===========================================================================
# Document identity tests
# ===========================================================================


def test_loader_creates_deterministic_document_id(
    tmp_path: Path,
) -> None:
    path = tmp_path / "stable.txt"
    path.write_text("Stable content", encoding="utf-8")

    first = TextFileLoader().load(path)[0]
    second = TextFileLoader().load(path)[0]

    assert first.document_id == second.document_id


# ===========================================================================
# Default registry tests
# ===========================================================================


def test_default_registry_contains_expected_extensions() -> None:
    registry = build_default_loader_registry()

    assert registry.supported_extensions == (
        ".csv",
        ".docx",
        ".htm",
        ".html",
        ".json",
        ".jsonl",
        ".markdown",
        ".md",
        ".pdf",
        ".pptx",
        ".rtf",
        ".txt",
        ".xlsx",
        ".xml",
        ".yaml",
        ".yml",
    )


@pytest.mark.parametrize(
    ("file_name", "expected_loader"),
    [
        ("notes.txt", TextFileLoader),
        ("notes.md", MarkdownLoader),
        ("notes.markdown", MarkdownLoader),
        ("notes.html", HTMLLoader),
        ("notes.htm", HTMLLoader),
        ("notes.xml", XMLLoader),
        ("notes.rtf", RTFLoader),
        ("notes.pdf", PDFLoader),
        ("notes.docx", DOCXLoader),
        ("notes.pptx", PPTXLoader),
        ("records.csv", CSVLoader),
        ("records.json", JSONLoader),
        ("records.jsonl", JSONLinesLoader),
        ("records.xlsx", XLSXLoader),
        ("config.yaml", YAMLLoader),
        ("config.yml", YAMLLoader),
    ],
)
def test_default_registry_resolves_correct_loader(
    file_name: str,
    expected_loader: type,
) -> None:
    registry = build_default_loader_registry()

    loader = registry.get_loader(file_name)

    assert isinstance(loader, expected_loader)
