
"""Tests for ingestion result models."""

from pathlib import Path

from plugrag.application.ingestion import (
    BatchIngestionResult,
    FileIngestionResult,
    IngestionStatus,
)
from plugrag.domain.models import Document


def make_document(document_id: str, content: str) -> Document:
    return Document(
        document_id=document_id,
        content=content,
        source="test.txt",
    )


def test_file_result_counts_retained_documents() -> None:
    result = FileIngestionResult(
        source_path=Path("sample.txt"),
        status=IngestionStatus.SUCCESS,
        documents=(
            make_document("doc-1", "First"),
            make_document("doc-2", "Second"),
        ),
        documents_extracted=2,
    )

    assert result.documents_ingested == 2
    assert result.documents_extracted == 2


def test_batch_result_aggregates_file_counts() -> None:
    successful = FileIngestionResult(
        source_path=Path("success.txt"),
        status=IngestionStatus.SUCCESS,
        documents=(make_document("doc-1", "Content"),),
        documents_extracted=1,
    )
    failed = FileIngestionResult(
        source_path=Path("failure.txt"),
        status=IngestionStatus.FAILED,
        error_type="RuntimeError",
        error_message="Loader failed",
    )
    skipped = FileIngestionResult(
        source_path=Path("unsupported.xyz"),
        status=IngestionStatus.SKIPPED,
        reason="Unsupported extension",
    )

    result = BatchIngestionResult(
        source=Path("documents"),
        files=(successful, failed, skipped),
    )

    assert result.files_discovered == 3
    assert result.files_succeeded == 1
    assert result.files_failed == 1
    assert result.files_skipped == 1
    assert result.documents_extracted == 1
    assert result.documents_ingested == 1
    assert result.has_failures is True
    assert result.is_successful is False


def test_batch_result_flattens_documents_in_file_order() -> None:
    first = make_document("doc-1", "First")
    second = make_document("doc-2", "Second")

    result = BatchIngestionResult(
        source=Path("documents"),
        files=(
            FileIngestionResult(
                source_path=Path("a.txt"),
                status=IngestionStatus.SUCCESS,
                documents=(first,),
            ),
            FileIngestionResult(
                source_path=Path("b.txt"),
                status=IngestionStatus.SUCCESS,
                documents=(second,),
            ),
        ),
    )

    assert result.documents == (first, second)
    assert result.documents_ingested == 2


def test_skipped_files_do_not_make_batch_unsuccessful() -> None:
    result = BatchIngestionResult(
        source=Path("documents"),
        files=(
            FileIngestionResult(
                source_path=Path("unsupported.xyz"),
                status=IngestionStatus.SKIPPED,
                reason="Unsupported extension",
            ),
        ),
    )

    assert result.is_successful is True
    assert result.has_failures is False
