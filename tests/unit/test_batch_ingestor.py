
"""Tests for batch document ingestion."""

from pathlib import Path

import pytest

from plugrag.application.ingestion import (
    BatchIngestor,
    DocumentLoaderRegistry,
    DuplicatePolicy,
    IngestionStatus,
)
from plugrag.domain.models import Document


class FakeLoader:
    """Simple loader used to isolate application-service tests."""

    def __init__(
        self,
        documents: list[Document] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.documents = documents or []
        self.error = error

    def load(self, file_path: Path) -> list[Document]:
        if self.error is not None:
            raise self.error

        return self.documents


class InvalidReturnLoader:
    """Loader that violates the document loader contract."""

    def load(self, file_path: Path) -> list[Document]:
        return "not a document list"  # type: ignore[return-value]


def make_document(
    document_id: str,
    content: str,
    *,
    metadata: dict | None = None,
) -> Document:
    return Document(
        document_id=document_id,
        content=content,
        source="test-source",
        metadata=metadata or {},
    )


def make_registry(loader: object) -> DocumentLoaderRegistry:
    registry = DocumentLoaderRegistry()
    registry.register(".txt", loader)  # type: ignore[arg-type]
    return registry


def test_ingests_single_file(tmp_path: Path) -> None:
    source = tmp_path / "document.txt"
    source.write_text("source", encoding="utf-8")

    registry = make_registry(
        FakeLoader([make_document("doc-1", "Extracted content")])
    )

    result = BatchIngestor(registry).ingest(source)

    assert result.files_discovered == 1
    assert result.files_succeeded == 1
    assert result.documents_ingested == 1
    assert result.documents[0].content == "Extracted content"


def test_ingests_directory_and_preserves_discovery_order(tmp_path: Path) -> None:
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"

    first.write_text("a", encoding="utf-8")
    second.write_text("b", encoding="utf-8")

    class PathAwareLoader:
        def load(self, file_path: Path) -> list[Document]:
            return [
                make_document(
                    f"doc-{file_path.stem}",
                    f"Content from {file_path.name}",
                )
            ]

    result = BatchIngestor(make_registry(PathAwareLoader())).ingest(tmp_path)

    assert [document.document_id for document in result.documents] == [
        "doc-a",
        "doc-b",
    ]


def test_unsupported_extension_is_skipped(tmp_path: Path) -> None:
    source = tmp_path / "unsupported.xyz"
    source.write_text("content", encoding="utf-8")

    result = BatchIngestor(DocumentLoaderRegistry()).ingest(source)

    assert result.files_skipped == 1
    assert result.files_failed == 0
    assert result.files[0].status is IngestionStatus.SKIPPED


def test_loader_failure_does_not_stop_batch(tmp_path: Path) -> None:
    failing_file = tmp_path / "a.txt"
    succeeding_file = tmp_path / "b.txt"

    failing_file.write_text("a", encoding="utf-8")
    succeeding_file.write_text("b", encoding="utf-8")

    class PathAwareLoader:
        def load(self, file_path: Path) -> list[Document]:
            if file_path.name == "a.txt":
                raise RuntimeError("Simulated loader failure")

            return [make_document("doc-b", "Successful content")]

    result = BatchIngestor(make_registry(PathAwareLoader())).ingest(tmp_path)

    assert result.files_failed == 1
    assert result.files_succeeded == 1
    assert result.documents_ingested == 1

    failed_result = result.files[0]
    assert failed_result.error_type == "RuntimeError"
    assert failed_result.error_message == "Simulated loader failure"


def test_duplicate_content_is_skipped_across_files(tmp_path: Path) -> None:
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"

    first.write_text("a", encoding="utf-8")
    second.write_text("b", encoding="utf-8")

    class DuplicateLoader:
        def load(self, file_path: Path) -> list[Document]:
            return [
                make_document(
                    f"doc-{file_path.stem}",
                    "Identical extracted content",
                )
            ]

    result = BatchIngestor(make_registry(DuplicateLoader())).ingest(tmp_path)

    assert result.documents_extracted == 2
    assert result.documents_ingested == 1
    assert result.duplicates_skipped == 1


def test_duplicate_content_is_skipped_within_one_file(tmp_path: Path) -> None:
    source = tmp_path / "multi.txt"
    source.write_text("source", encoding="utf-8")

    loader = FakeLoader(
        [
            make_document("doc-1", "Repeated content"),
            make_document("doc-2", "Repeated content"),
            make_document("doc-3", "Different content"),
        ]
    )

    result = BatchIngestor(make_registry(loader)).ingest(source)

    assert result.documents_extracted == 3
    assert result.documents_ingested == 2
    assert result.duplicates_skipped == 1


def test_keep_all_policy_retains_duplicates(tmp_path: Path) -> None:
    source = tmp_path / "multi.txt"
    source.write_text("source", encoding="utf-8")

    loader = FakeLoader(
        [
            make_document("doc-1", "Repeated content"),
            make_document("doc-2", "Repeated content"),
        ]
    )

    result = BatchIngestor(
        make_registry(loader),
        duplicate_policy=DuplicatePolicy.KEEP_ALL,
    ).ingest(source)

    assert result.documents_ingested == 2
    assert result.duplicates_skipped == 0


def test_metadata_is_enriched_without_losing_loader_metadata(
    tmp_path: Path,
) -> None:
    source = tmp_path / "metadata.txt"
    source.write_text("source", encoding="utf-8")

    loader_document = make_document(
        "doc-1",
        "Metadata test",
        metadata={"author": "Ayman", "page": 3},
    )

    result = BatchIngestor(
        make_registry(FakeLoader([loader_document]))
    ).ingest(source)

    enriched = result.documents[0]

    assert enriched.metadata["author"] == "Ayman"
    assert enriched.metadata["page"] == 3
    assert enriched.metadata["ingestion"]["source_name"] == "metadata.txt"
    assert enriched.metadata["ingestion"]["file_extension"] == ".txt"
    assert enriched.metadata["ingestion"]["source_path"] == str(source.resolve())
    assert len(enriched.metadata["ingestion"]["content_sha256"]) == 64

    # The original loader-produced document remains unchanged.
    assert "ingestion" not in loader_document.metadata


def test_existing_ingestion_metadata_is_preserved(tmp_path: Path) -> None:
    source = tmp_path / "metadata.txt"
    source.write_text("source", encoding="utf-8")

    document = make_document(
        "doc-1",
        "Content",
        metadata={"ingestion": {"loader": "custom-loader"}},
    )

    result = BatchIngestor(
        make_registry(FakeLoader([document]))
    ).ingest(source)

    assert result.documents[0].metadata["ingestion"]["loader"] == "custom-loader"
    assert result.documents[0].metadata["ingestion"]["source_name"] == "metadata.txt"


def test_empty_loader_result_is_skipped(tmp_path: Path) -> None:
    source = tmp_path / "empty.txt"
    source.write_text("source", encoding="utf-8")

    result = BatchIngestor(
        make_registry(FakeLoader([]))
    ).ingest(source)

    assert result.files_skipped == 1
    assert result.documents_extracted == 0
    assert result.files[0].reason == "The loader extracted no documents."


def test_invalid_loader_return_is_reported_as_failure(tmp_path: Path) -> None:
    source = tmp_path / "invalid.txt"
    source.write_text("source", encoding="utf-8")

    result = BatchIngestor(make_registry(InvalidReturnLoader())).ingest(source)

    assert result.files_failed == 1
    assert result.files[0].error_type == "TypeError"


def test_loader_returning_invalid_document_is_reported_as_failure(
    tmp_path: Path,
) -> None:
    source = tmp_path / "invalid.txt"
    source.write_text("source", encoding="utf-8")

    class InvalidDocumentLoader:
        def load(self, file_path: Path) -> list[Document]:
            return ["not a document"]  # type: ignore[list-item]

    result = BatchIngestor(
        make_registry(InvalidDocumentLoader())
    ).ingest(source)

    assert result.files_failed == 1
    assert result.files[0].error_type == "TypeError"


def test_nonexistent_batch_source_raises_file_not_found(
    tmp_path: Path,
) -> None:
    registry = DocumentLoaderRegistry()

    with pytest.raises(FileNotFoundError):
        BatchIngestor(registry).ingest(tmp_path / "missing")


def test_duplicate_state_is_reset_for_each_batch(tmp_path: Path) -> None:
    source = tmp_path / "document.txt"
    source.write_text("source", encoding="utf-8")

    registry = make_registry(
        FakeLoader([make_document("doc-1", "Same content")])
    )
    ingestor = BatchIngestor(registry)

    first_result = ingestor.ingest(source)
    second_result = ingestor.ingest(source)

    assert first_result.documents_ingested == 1
    assert second_result.documents_ingested == 1
    assert first_result.duplicates_skipped == 0
    assert second_result.duplicates_skipped == 0
