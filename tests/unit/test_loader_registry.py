
"""
Unit tests for DocumentLoaderRegistry.

These tests use a lightweight fake loader. They do not require
PDF, Word, Excel, or other document-processing dependencies.
"""

from pathlib import Path

import pytest

from plugrag.application.ingestion import DocumentLoaderRegistry
from plugrag.domain.models import Document


class FakeDocumentLoader:
    """Minimal loader used to test registry behavior."""

    def load(self, file_path: Path) -> list[Document]:
        return [
            Document(
                document_id="test-document",
                content="Test content.",
                source=file_path.name,
            )
        ]


class InvalidLoader:
    """Object intentionally missing the required load() method."""


@pytest.fixture
def registry() -> DocumentLoaderRegistry:
    """Provide a fresh registry for each test."""

    return DocumentLoaderRegistry()


@pytest.fixture
def fake_loader() -> FakeDocumentLoader:
    """Provide a valid fake loader."""

    return FakeDocumentLoader()


def test_register_and_resolve_loader(
    registry: DocumentLoaderRegistry,
    fake_loader: FakeDocumentLoader,
) -> None:
    registry.register(".txt", fake_loader)

    resolved = registry.get_loader(Path("notes.txt"))

    assert resolved is fake_loader


def test_extension_registration_is_case_insensitive(
    registry: DocumentLoaderRegistry,
    fake_loader: FakeDocumentLoader,
) -> None:
    registry.register(".PDF", fake_loader)

    resolved = registry.get_loader(Path("research.pdf"))

    assert resolved is fake_loader


def test_supported_extensions_are_sorted(
    registry: DocumentLoaderRegistry,
    fake_loader: FakeDocumentLoader,
) -> None:
    registry.register(".txt", fake_loader)
    registry.register(".pdf", fake_loader)
    registry.register(".docx", fake_loader)

    assert registry.supported_extensions == (
        ".docx",
        ".pdf",
        ".txt",
    )


def test_duplicate_registration_is_rejected(
    registry: DocumentLoaderRegistry,
    fake_loader: FakeDocumentLoader,
) -> None:
    registry.register(".txt", fake_loader)

    with pytest.raises(ValueError, match="already registered"):
        registry.register(".txt", fake_loader)


def test_existing_loader_can_be_replaced(
    registry: DocumentLoaderRegistry,
    fake_loader: FakeDocumentLoader,
) -> None:
    replacement_loader = FakeDocumentLoader()

    registry.register(".txt", fake_loader)
    registry.register(
        ".txt",
        replacement_loader,
        replace=True,
    )

    assert registry.get_loader("notes.txt") is replacement_loader


@pytest.mark.parametrize(
    "extension",
    [
        "",
        " ",
        ".",
        "txt",
        "/txt",
        ".txt/pdf",
        ".txt\\pdf",
    ],
)
def test_invalid_extensions_are_rejected(
    registry: DocumentLoaderRegistry,
    fake_loader: FakeDocumentLoader,
    extension: str,
) -> None:
    with pytest.raises(ValueError):
        registry.register(extension, fake_loader)


def test_loader_without_load_method_is_rejected(
    registry: DocumentLoaderRegistry,
) -> None:
    with pytest.raises(TypeError, match="load"):
        registry.register(".txt", InvalidLoader())


def test_unsupported_extension_is_rejected(
    registry: DocumentLoaderRegistry,
    fake_loader: FakeDocumentLoader,
) -> None:
    registry.register(".txt", fake_loader)

    with pytest.raises(ValueError, match="Unsupported document format"):
        registry.get_loader(Path("research.pdf"))


def test_file_without_extension_is_rejected(
    registry: DocumentLoaderRegistry,
    fake_loader: FakeDocumentLoader,
) -> None:
    registry.register(".txt", fake_loader)

    with pytest.raises(ValueError, match="no extension"):
        registry.get_loader(Path("README"))


def test_empty_registry_reports_no_registered_formats(
    registry: DocumentLoaderRegistry,
) -> None:
    with pytest.raises(ValueError, match="none registered"):
        registry.get_loader(Path("research.pdf"))
