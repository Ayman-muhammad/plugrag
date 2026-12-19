
"""Integration tests for the default ingestion loader registry."""

from pathlib import Path

from plugrag.application.ingestion import build_default_loader_registry
from plugrag.infrastructure.loaders.csv_loader import CSVLoader
from plugrag.infrastructure.loaders.json_loader import (
    JSONLinesLoader,
    JSONLoader,
)
from plugrag.infrastructure.loaders.xlsx_loader import XLSXLoader
from plugrag.infrastructure.loaders.yaml_loader import YAMLLoader


def test_default_registry_registers_structured_data_loaders() -> None:
    """Verify JSON, JSONL, CSV, XLSX, and YAML registration."""

    registry = build_default_loader_registry()

    assert isinstance(
        registry.get_loader(Path("customers.json")),
        JSONLoader,
    )

    assert isinstance(
        registry.get_loader(Path("events.jsonl")),
        JSONLinesLoader,
    )

    assert isinstance(
        registry.get_loader(Path("customers.csv")),
        CSVLoader,
    )

    assert isinstance(
        registry.get_loader(Path("financial_report.xlsx")),
        XLSXLoader,
    )

    assert isinstance(
        registry.get_loader(Path("application.yaml")),
        YAMLLoader,
    )

    assert isinstance(
        registry.get_loader(Path("application.yml")),
        YAMLLoader,
    )


def test_yaml_extensions_share_the_same_loader_instance() -> None:
    """Both YAML extensions should use the same configured loader."""

    registry = build_default_loader_registry()

    yaml_loader = registry.get_loader("application.yaml")
    yml_loader = registry.get_loader("application.yml")

    assert yaml_loader is yml_loader


def test_default_registry_exposes_all_supported_extensions() -> None:
    """Verify the complete extension list after YAML integration."""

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
