
"""Unit tests for immutable retrieved evidence snapshots."""

from __future__ import annotations

from types import MappingProxyType

import pytest

from plugrag.domain.models.chunk import Chunk
from plugrag.domain.models.embedded_chunk import EmbeddedChunk
from plugrag.domain.models.retrieved_evidence import RetrievedEvidence
from plugrag.domain.models.vector_search_result import VectorSearchResult


def make_search_result(
    *,
    metadata: dict | None = None,
    score: float = 0.875,
) -> VectorSearchResult:
    """Build a representative retrieval result for evidence tests."""

    chunk = Chunk(
        chunk_id="document-001_chunk_0",
        document_id="document-001",
        source="handbook.pdf",
        content="PlugRAG separates domain contracts from infrastructure.",
        chunk_index=0,
        start_char=0,
        end_char=57,
        metadata=metadata if metadata is not None else {},
    )

    embedded_chunk = EmbeddedChunk(
        chunk=chunk,
        vector=(0.1, 0.2, 0.3),
        model_name="test-embedding-model",
    )

    return VectorSearchResult(
        embedded_chunk=embedded_chunk,
        score=score,
    )


def test_from_search_result_preserves_provenance_and_score() -> None:
    """The snapshot retains all fields needed for source attribution."""

    result = make_search_result(
        metadata={
            "file_name": "handbook.pdf",
            "ingestion": {
                "content_sha256": "abc123",
                "source_name": "handbook.pdf",
            },
        }
    )

    evidence = RetrievedEvidence.from_search_result(result)

    assert evidence.chunk_id == "document-001_chunk_0"
    assert evidence.document_id == "document-001"
    assert evidence.source == "handbook.pdf"
    assert (
        evidence.content
        == "PlugRAG separates domain contracts from infrastructure."
    )
    assert evidence.score == pytest.approx(0.875)
    assert evidence.chunk_index == 0
    assert evidence.start_char == 0
    assert evidence.end_char == 57
    assert evidence.metadata["file_name"] == "handbook.pdf"
    assert evidence.metadata["ingestion"]["content_sha256"] == "abc123"


def test_snapshot_does_not_retain_mutable_chunk_reference() -> None:
    """Later changes to the source Chunk cannot rewrite retrieved evidence."""

    result = make_search_result(
        metadata={"classification": {"labels": ["internal", "technical"]}}
    )

    evidence = RetrievedEvidence.from_search_result(result)
    original_chunk = result.embedded_chunk.chunk

    original_chunk.content = "Changed after retrieval."
    original_chunk.source = "renamed.pdf"
    original_chunk.metadata["new_field"] = "new value"

    assert evidence.content == (
        "PlugRAG separates domain contracts from infrastructure."
    )
    assert evidence.source == "handbook.pdf"
    assert "new_field" not in evidence.metadata


def test_metadata_is_deeply_copied_and_frozen() -> None:
    """Nested source mappings and sequences cannot mutate the snapshot."""

    labels = ["internal", "technical"]
    ingestion = {
        "content_sha256": "abc123",
        "labels": labels,
    }
    metadata = {
        "file_name": "handbook.pdf",
        "ingestion": ingestion,
    }

    evidence = RetrievedEvidence.from_search_result(
        make_search_result(metadata=metadata)
    )

    labels.append("modified")
    ingestion["content_sha256"] = "changed"
    metadata["another_field"] = "changed"

    assert evidence.metadata["file_name"] == "handbook.pdf"
    assert evidence.metadata["ingestion"]["content_sha256"] == "abc123"
    assert evidence.metadata["ingestion"]["labels"] == (
        "internal",
        "technical",
    )

    assert isinstance(evidence.metadata, MappingProxyType)
    assert isinstance(evidence.metadata["ingestion"], MappingProxyType)

    with pytest.raises(TypeError):
        evidence.metadata["new"] = "value"  # type: ignore[index]

    with pytest.raises(TypeError):
        evidence.metadata["ingestion"]["new"] = "value"  # type: ignore[index]

    with pytest.raises(AttributeError):
        evidence.metadata["ingestion"]["labels"].append("new")  # type: ignore[union-attr]


def test_metadata_supports_nested_json_values() -> None:
    """Common loader metadata structures remain representable."""

    evidence = RetrievedEvidence.from_search_result(
        make_search_result(
            metadata={
                "record_index": 3,
                "physical_line_number": 8,
                "column_count": 2,
                "columns": ["name", "description"],
                "record_type": "csv_row",
                "ingestion": {
                    "source_path": "C:/documents/data.csv",
                    "content_sha256": "def456",
                    "verified": True,
                    "optional": None,
                    "confidence": 0.95,
                },
            }
        )
    )

    assert evidence.metadata["record_index"] == 3
    assert evidence.metadata["columns"] == ("name", "description")
    assert evidence.metadata["ingestion"]["verified"] is True
    assert evidence.metadata["ingestion"]["optional"] is None
    assert evidence.metadata["ingestion"]["confidence"] == 0.95


def test_metadata_accepts_tuples_as_json_array_inputs() -> None:
    """Tuple inputs are snapshotted as immutable ordered sequences."""

    evidence = RetrievedEvidence.from_search_result(
        make_search_result(metadata={"values": (1, 2, 3)})
    )

    assert evidence.metadata["values"] == (1, 2, 3)


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        object(),
        {1: "non-string key"},
    ],
)
def test_metadata_rejects_invalid_json_values(
    invalid_value: object,
) -> None:
    """Non-finite numbers and unsupported metadata values are rejected."""

    with pytest.raises((TypeError, ValueError)):
        RetrievedEvidence.from_search_result(
            make_search_result(metadata={"invalid": invalid_value})
        )


def test_metadata_rejects_cyclic_mappings() -> None:
    """Cyclic mappings cannot be represented as JSON metadata."""

    metadata: dict[str, object] = {}
    metadata["self"] = metadata

    with pytest.raises(ValueError, match="cyclic mapping"):
        RetrievedEvidence.from_search_result(
            make_search_result(metadata=metadata)
        )


def test_metadata_rejects_cyclic_sequences() -> None:
    """Cyclic lists cannot be represented as JSON metadata."""

    values: list[object] = []
    values.append(values)

    with pytest.raises(ValueError, match="cyclic sequence"):
        RetrievedEvidence.from_search_result(
            make_search_result(metadata={"values": values})
        )


def test_shared_non_cyclic_metadata_objects_are_supported() -> None:
    """Repeated references are copied independently when no cycle exists."""

    shared = {"source": "loader"}
    evidence = RetrievedEvidence.from_search_result(
        make_search_result(
            metadata={
                "first": shared,
                "second": shared,
            }
        )
    )

    assert evidence.metadata["first"] == {"source": "loader"}
    assert evidence.metadata["second"] == {"source": "loader"}
    assert evidence.metadata["first"] is not evidence.metadata["second"]


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    [
        ("chunk_id", ""),
        ("document_id", " "),
        ("source", ""),
        ("content", " "),
    ],
)
def test_required_text_fields_must_not_be_empty(
    field_name: str,
    field_value: str,
) -> None:
    """Provenance identifiers and content must be meaningful strings."""

    values = {
        "chunk_id": "chunk-1",
        "document_id": "document-1",
        "source": "source.pdf",
        "content": "Some content.",
        "score": 0.5,
        "chunk_index": 0,
        "start_char": 0,
        "end_char": 13,
        "metadata": {},
    }
    values[field_name] = field_value

    with pytest.raises(ValueError):
        RetrievedEvidence(**values)


@pytest.mark.parametrize(
    "invalid_score",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "0.5",
    ],
)
def test_score_must_be_finite_numeric_value(
    invalid_score: object,
) -> None:
    """Scores must be finite real numbers, not booleans or strings."""

    with pytest.raises(ValueError, match="score"):
        RetrievedEvidence(
            chunk_id="chunk-1",
            document_id="document-1",
            source="source.pdf",
            content="Some content.",
            score=invalid_score,  # type: ignore[arg-type]
            chunk_index=0,
            start_char=0,
            end_char=13,
            metadata={},
        )


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    [
        ("chunk_index", -1),
        ("chunk_index", True),
        ("start_char", -1),
        ("start_char", True),
        ("end_char", -1),
        ("end_char", True),
    ],
)
def test_offsets_and_chunk_index_must_be_non_negative_integers(
    field_name: str,
    field_value: object,
) -> None:
    """Offsets and chunk indexes reject negatives and boolean values."""

    values = {
        "chunk_id": "chunk-1",
        "document_id": "document-1",
        "source": "source.pdf",
        "content": "Some content.",
        "score": 0.5,
        "chunk_index": 0,
        "start_char": 0,
        "end_char": 13,
        "metadata": {},
    }
    values[field_name] = field_value

    with pytest.raises(ValueError):
        RetrievedEvidence(**values)


def test_end_offset_must_be_greater_than_start_offset() -> None:
    """Character ranges must be non-empty and ordered."""

    with pytest.raises(ValueError, match="end_char"):
        RetrievedEvidence(
            chunk_id="chunk-1",
            document_id="document-1",
            source="source.pdf",
            content="Some content.",
            score=0.5,
            chunk_index=0,
            start_char=10,
            end_char=10,
            metadata={},
        )


@pytest.mark.parametrize(
    "invalid_metadata",
    [
        None,
        [],
        "metadata",
        42,
    ],
)
def test_metadata_must_be_a_mapping(
    invalid_metadata: object,
) -> None:
    """The top-level metadata container must be a mapping."""

    with pytest.raises(TypeError, match="metadata"):
        RetrievedEvidence(
            chunk_id="chunk-1",
            document_id="document-1",
            source="source.pdf",
            content="Some content.",
            score=0.5,
            chunk_index=0,
            start_char=0,
            end_char=13,
            metadata=invalid_metadata,  # type: ignore[arg-type]
        )


def test_from_search_result_rejects_wrong_input_type() -> None:
    """The factory accepts only the established retrieval result contract."""

    with pytest.raises(TypeError, match="VectorSearchResult"):
        RetrievedEvidence.from_search_result("not a search result")  # type: ignore[arg-type]


def test_evidence_model_is_frozen() -> None:
    """Top-level evidence fields cannot be reassigned."""

    evidence = RetrievedEvidence.from_search_result(make_search_result())

    with pytest.raises(AttributeError):
        evidence.content = "Modified content."  # type: ignore[misc]
