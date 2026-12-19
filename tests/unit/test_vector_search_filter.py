"""Tests for the database-independent vector search filter model."""

import pytest

from plugrag.domain.models import VectorSearchFilter


def test_default_filter_contains_no_conditions() -> None:
    search_filter = VectorSearchFilter()

    assert search_filter.source is None
    assert search_filter.document_id is None
    assert search_filter.metadata == {}
    assert search_filter.is_empty is True


def test_source_filter_is_preserved() -> None:
    search_filter = VectorSearchFilter(source="finance.pdf")

    assert search_filter.source == "finance.pdf"
    assert search_filter.is_empty is False


def test_document_id_filter_is_preserved() -> None:
    search_filter = VectorSearchFilter(document_id="document-123")

    assert search_filter.document_id == "document-123"
    assert search_filter.is_empty is False


def test_metadata_filters_are_preserved() -> None:
    search_filter = VectorSearchFilter(
        metadata={
            "category": "finance",
            "verified": True,
            "page": 5,
            "confidence": 0.95,
        }
    )

    assert search_filter.metadata == {
        "category": "finance",
        "verified": True,
        "page": 5,
        "confidence": 0.95,
    }


def test_multiple_conditions_can_be_combined() -> None:
    search_filter = VectorSearchFilter(
        source="finance.pdf",
        document_id="document-123",
        metadata={"category": "finance"},
    )

    assert search_filter.source == "finance.pdf"
    assert search_filter.document_id == "document-123"
    assert search_filter.metadata["category"] == "finance"
    assert search_filter.is_empty is False


@pytest.mark.parametrize("field_name", ["source", "document_id"])
def test_rejects_non_string_identifiers(field_name: str) -> None:
    with pytest.raises(TypeError):
        VectorSearchFilter(**{field_name: 123})


@pytest.mark.parametrize("field_name", ["source", "document_id"])
def test_rejects_blank_identifiers(field_name: str) -> None:
    with pytest.raises(ValueError):
        VectorSearchFilter(**{field_name: "   "})


def test_strips_identifier_whitespace() -> None:
    search_filter = VectorSearchFilter(
        source=" finance.pdf ",
        document_id=" document-123 ",
    )

    assert search_filter.source == "finance.pdf"
    assert search_filter.document_id == "document-123"


def test_rejects_non_mapping_metadata() -> None:
    with pytest.raises(TypeError, match="mapping"):
        VectorSearchFilter(metadata="finance")


def test_rejects_empty_metadata_keys() -> None:
    with pytest.raises(ValueError, match="keys cannot be empty"):
        VectorSearchFilter(metadata={"": "finance"})


def test_rejects_non_string_metadata_keys() -> None:
    with pytest.raises(TypeError, match="keys must be strings"):
        VectorSearchFilter(metadata={123: "finance"})


def test_rejects_nested_metadata_paths() -> None:
    with pytest.raises(ValueError, match="top-level"):
        VectorSearchFilter(metadata={"attributes.verified": True})


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        {},
        object(),
    ],
)
def test_rejects_unsupported_metadata_values(value: object) -> None:
    with pytest.raises(TypeError, match="must be"):
        VectorSearchFilter(metadata={"category": value})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_metadata_values(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        VectorSearchFilter(metadata={"confidence": value})


def test_metadata_is_defensively_copied() -> None:
    original = {"category": "finance"}

    search_filter = VectorSearchFilter(metadata=original)

    original["category"] = "engineering"

    assert search_filter.metadata["category"] == "finance"


def test_metadata_is_immutable() -> None:
    search_filter = VectorSearchFilter(
        metadata={"category": "finance"}
    )

    with pytest.raises(TypeError):
        search_filter.metadata["category"] = "engineering"