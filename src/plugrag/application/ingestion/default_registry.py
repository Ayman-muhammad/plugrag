
"""
Default document loader configuration.

This module assembles infrastructure adapters into the
application-level document loader registry.

The registry remains format-agnostic. Individual loaders own
document parsing, validation, extraction, and source metadata.
"""

from plugrag.application.ingestion.loader_registry import (
    DocumentLoaderRegistry,
)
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


def build_default_loader_registry() -> DocumentLoaderRegistry:
    """
    Build a registry containing all currently supported loaders.

    Each extension is explicitly associated with its appropriate
    infrastructure adapter.

    Returns:
        A configured document loader registry.
    """

    registry = DocumentLoaderRegistry()

    # Plain text.
    registry.register(".txt", TextFileLoader())

    # Markdown.
    markdown_loader = MarkdownLoader()
    registry.register(".md", markdown_loader)
    registry.register(".markdown", markdown_loader)

    # Web documents.
    html_loader = HTMLLoader()
    registry.register(".html", html_loader)
    registry.register(".htm", html_loader)

    # Structured text documents.
    registry.register(".xml", XMLLoader())
    registry.register(".rtf", RTFLoader())

    # PDF documents.
    registry.register(".pdf", PDFLoader())

    # Microsoft Office documents.
    registry.register(".docx", DOCXLoader())
    registry.register(".pptx", PPTXLoader())
    registry.register(".xlsx", XLSXLoader())

    # Structured data documents.
    registry.register(".json", JSONLoader())
    registry.register(".jsonl", JSONLinesLoader())
    registry.register(".csv", CSVLoader())

    # YAML documents.
    yaml_loader = YAMLLoader()
    registry.register(".yaml", yaml_loader)
    registry.register(".yml", yaml_loader)

    return registry
