"""Resource-limit tests for text-based document loaders."""

from pathlib import Path

import pytest

from plugrag.infrastructure.loaders.html_loader import HTMLLoader
from plugrag.infrastructure.loaders.markdown_loader import MarkdownLoader
from plugrag.infrastructure.loaders.rtf_loader import RTFLoader
from plugrag.infrastructure.loaders.text_loader import TextFileLoader

LOADER_CASES = [
    (TextFileLoader, ".txt", "Plain text content."),
    (MarkdownLoader, ".md", "# Markdown content"),
    (HTMLLoader, ".html", "<html><body>HTML content.</body></html>"),
    (RTFLoader, ".rtf", r"{\rtf1\ansi RTF content.}"),
]


@pytest.mark.parametrize(
    ("loader_class", "extension", "content"),
    LOADER_CASES,
)
def test_text_loaders_use_bounded_default_limits(
    loader_class: type,
    extension: str,
    content: str,
) -> None:
    loader = loader_class()

    assert loader.max_file_size_bytes == 50 * 1024 * 1024


@pytest.mark.parametrize(
    ("loader_class", "extension", "content"),
    LOADER_CASES,
)
@pytest.mark.parametrize(
    "invalid_limit",
    [0, -1, True, 1.5],
)
def test_text_loaders_reject_invalid_resource_limits(
    loader_class: type,
    extension: str,
    content: str,
    invalid_limit: float,
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        loader_class(max_file_size_bytes=invalid_limit)


@pytest.mark.parametrize(
    ("loader_class", "extension", "content"),
    LOADER_CASES,
)
def test_text_loaders_accept_custom_resource_limits(
    loader_class: type,
    extension: str,
    content: str,
    tmp_path: Path,
) -> None:
    path = tmp_path / f"custom{extension}"
    path.write_text(content, encoding="utf-8")

    loader = loader_class(max_file_size_bytes=1024)

    documents = loader.load(path)

    assert len(documents) == 1
    assert loader.max_file_size_bytes == 1024


@pytest.mark.parametrize(
    ("loader_class", "extension", "content"),
    LOADER_CASES,
)
def test_text_loaders_reject_files_exceeding_size_limit(
    loader_class: type,
    extension: str,
    content: str,
    tmp_path: Path,
) -> None:
    path = tmp_path / f"large{extension}"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="maximum allowed size"):
        loader_class(max_file_size_bytes=1).load(path)


@pytest.mark.parametrize(
    ("loader_class", "extension", "content"),
    LOADER_CASES,
)
def test_text_loaders_accept_files_at_exact_size_limit(
    loader_class: type,
    extension: str,
    content: str,
    tmp_path: Path,
) -> None:
    path = tmp_path / f"exact_size{extension}"
    path.write_text(content, encoding="utf-8")

    file_size = path.stat().st_size

    documents = loader_class(
        max_file_size_bytes=file_size,
    ).load(path)

    assert len(documents) == 1
    assert documents[0].content


@pytest.mark.parametrize(
    ("loader_class", "extension", "content"),
    LOADER_CASES,
)
def test_text_loaders_preserve_existing_document_format(
    loader_class: type,
    extension: str,
    content: str,
    tmp_path: Path,
) -> None:
    path = tmp_path / f"format{extension}"
    path.write_text(content, encoding="utf-8")

    documents = loader_class().load(path)

    expected_formats = {
        TextFileLoader: "txt",
        MarkdownLoader: "markdown",
        HTMLLoader: "html",
        RTFLoader: "rtf",
    }

    assert documents[0].metadata["format"] == expected_formats[loader_class]


def test_text_file_size_validator_rejects_invalid_limit(
    tmp_path: Path,
) -> None:
    from plugrag.infrastructure.loaders._utils import validate_file_size

    path = tmp_path / "notes.txt"
    path.write_text("Content", encoding="utf-8")

    with pytest.raises(ValueError, match="positive integer"):
        validate_file_size(
            path,
            max_file_size_bytes=True,
            format_name="Text",
        )
