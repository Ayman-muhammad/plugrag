"""HTTP contract tests for the document upload endpoint."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from plugrag.api.dependencies import (
    get_document_indexing_service,
    get_supported_document_extensions,
    get_upload_settings,
)
from plugrag.api.router import router
from plugrag.application.ingestion.document_indexing_result import (
    DocumentIndexingResult,
    DocumentIndexingStatus,
)


def indexed_result() -> DocumentIndexingResult:
    """Return a successful one-chunk indexing result."""

    return DocumentIndexingResult(
        status=DocumentIndexingStatus.INDEXED,
        chunks_created=1,
        chunks_embedded=1,
        chunks_indexed=1,
        duration_seconds=0.01,
    )


class FakeDocumentIndexingService:
    """Configurable indexing-service test double."""

    def __init__(
        self,
        outcome: DocumentIndexingResult | Exception | None = None,
    ) -> None:
        self.outcome = outcome
        self.indexed_paths: list[Path] = []

    def index_file(self, stored_path: str | Path) -> DocumentIndexingResult:
        """Record the stored path and return or raise the configured outcome."""

        path = Path(stored_path)
        self.indexed_paths.append(path)

        if isinstance(self.outcome, Exception):
            raise self.outcome

        return self.outcome or indexed_result()


def create_client(
    tmp_path: Path,
    indexing_service: FakeDocumentIndexingService,
    *,
    max_file_bytes: int = 1024 * 1024,
    max_upload_files: int = 10,
    supported_extensions: tuple[str, ...] = (".txt", ".md"),
) -> TestClient:
    """Create an isolated FastAPI test client with upload dependencies."""

    storage_directory = tmp_path / "documents"

    settings = SimpleNamespace(
        document_storage_directory=storage_directory,
        max_upload_file_bytes=max_file_bytes,
        max_upload_files=max_upload_files,
    )

    app = FastAPI()
    app.include_router(router)

    app.dependency_overrides[get_document_indexing_service] = (
        lambda: indexing_service
    )
    app.dependency_overrides[get_upload_settings] = lambda: settings
    app.dependency_overrides[get_supported_document_extensions] = (
        lambda: supported_extensions
    )

    return TestClient(app)


def upload(
    client: TestClient,
    files: list[tuple[str, tuple[str, bytes, str]]],
) -> Any:
    """Submit repeated multipart file fields."""

    return client.post(
        "/v1/documents",
        files=files,
    )


def test_upload_persists_file_with_uuid_name_and_safe_display_filename(
    tmp_path: Path,
) -> None:
    """Client path components must never become part of the storage path."""

    service = FakeDocumentIndexingService()
    client = create_client(tmp_path, service)

    response = upload(
        client,
        [
            (
                "files",
                (
                    r"..\private\notes.txt",
                    b"PlugRAG upload test",
                    "text/plain",
                ),
            )
        ],
    )

    assert response.status_code == 200

    body = response.json()

    assert body["total_files"] == 1
    assert body["indexed_count"] == 1
    assert body["files"][0]["filename"] == "notes.txt"
    assert body["files"][0]["status"] == "indexed"

    assert len(service.indexed_paths) == 1

    stored_path = service.indexed_paths[0]

    assert stored_path.parent == tmp_path / "documents"
    assert stored_path.name.endswith(".txt")
    assert len(stored_path.stem) == 32
    assert stored_path.read_bytes() == b"PlugRAG upload test"


def test_unsupported_file_does_not_block_supported_file(
    tmp_path: Path,
) -> None:
    """Unsupported extensions are rejected independently."""

    service = FakeDocumentIndexingService()
    client = create_client(tmp_path, service)

    response = upload(
        client,
        [
            (
                "files",
                ("malware.exe", b"not supported", "application/octet-stream"),
            ),
            (
                "files",
                ("notes.txt", b"supported content", "text/plain"),
            ),
        ],
    )

    assert response.status_code == 200

    body = response.json()

    assert body["total_files"] == 2
    assert body["rejected_count"] == 1
    assert body["indexed_count"] == 1

    rejected, indexed = body["files"]

    assert rejected["status"] == "rejected"
    assert rejected["error"]["code"] == "unsupported_file_type"

    assert indexed["status"] == "indexed"
    assert len(service.indexed_paths) == 1


def test_oversized_file_is_removed_and_later_file_is_processed(
    tmp_path: Path,
) -> None:
    """A per-file size violation must not block subsequent uploads."""

    service = FakeDocumentIndexingService()
    client = create_client(
        tmp_path,
        service,
        max_file_bytes=4,
    )

    response = upload(
        client,
        [
            (
                "files",
                ("large.txt", b"12345", "text/plain"),
            ),
            (
                "files",
                ("small.txt", b"1234", "text/plain"),
            ),
        ],
    )

    assert response.status_code == 200

    body = response.json()

    assert body["total_files"] == 2
    assert body["rejected_count"] == 1
    assert body["indexed_count"] == 1

    rejected, indexed = body["files"]

    assert rejected["status"] == "rejected"
    assert rejected["error"]["code"] == "file_too_large"

    assert indexed["status"] == "indexed"
    assert len(service.indexed_paths) == 1

    stored_files = list((tmp_path / "documents").iterdir())

    assert len(stored_files) == 1
    assert stored_files[0].read_bytes() == b"1234"


def test_unexpected_indexing_exception_is_sanitized_and_file_retained_for_recovery(
    tmp_path: Path,
) -> None:
    """Unexpected indexing exceptions must not leak paths or diagnostics."""

    service = FakeDocumentIndexingService(
        RuntimeError("private diagnostic /secret/internal/path")
    )
    client = create_client(tmp_path, service)

    response = upload(
        client,
        [
            (
                "files",
                ("notes.txt", b"content", "text/plain"),
            )
        ],
    )

    assert response.status_code == 200

    body = response.json()

    assert body["failed_count"] == 1
    assert body["files"][0]["status"] == "failed"
    assert body["files"][0]["error"]["code"] == "indexing_failed"

    response_text = response.text

    assert "private diagnostic" not in response_text
    assert "/secret/internal/path" not in response_text

    assert len(service.indexed_paths) == 1
    assert service.indexed_paths[0].is_file()


def test_application_indexing_failure_is_returned_as_failed(
    tmp_path: Path,
) -> None:
    """A structured application failure maps to a sanitized file failure."""

    service = FakeDocumentIndexingService(
        DocumentIndexingResult(
            status=DocumentIndexingStatus.FAILED,
            chunks_created=2,
            chunks_embedded=1,
            chunks_indexed=0,
            duration_seconds=0.02,
            error_stage="vector_indexing",
            error_type="InternalVectorStoreError",
        )
    )
    client = create_client(tmp_path, service)

    response = upload(
        client,
        [
            (
                "files",
                ("notes.txt", b"content", "text/plain"),
            )
        ],
    )

    assert response.status_code == 200

    body = response.json()

    assert body["failed_count"] == 1

    result = body["files"][0]

    assert result["status"] == "failed"
    assert result["chunks_created"] == 2
    assert result["chunks_embedded"] == 1
    assert result["chunks_indexed"] == 0
    assert result["error"]["code"] == "indexing_failed"

    assert "InternalVectorStoreError" not in response.text


def test_partial_success_is_preserved(
    tmp_path: Path,
) -> None:
    """Partial indexing outcomes retain their chunk counts."""

    service = FakeDocumentIndexingService(
        DocumentIndexingResult(
            status=DocumentIndexingStatus.PARTIAL_SUCCESS,
            chunks_created=3,
            chunks_embedded=2,
            chunks_indexed=2,
            duration_seconds=0.03,
        )
    )
    client = create_client(tmp_path, service)

    response = upload(
        client,
        [
            (
                "files",
                ("notes.txt", b"content", "text/plain"),
            )
        ],
    )

    assert response.status_code == 200

    body = response.json()

    assert body["partial_success_count"] == 1

    result = body["files"][0]

    assert result["status"] == "partial_success"
    assert result["chunks_created"] == 3
    assert result["chunks_embedded"] == 2
    assert result["chunks_indexed"] == 2
    assert result["error"] is None


def test_skipped_result_is_preserved(
    tmp_path: Path,
) -> None:
    """Documents without indexable chunks retain the skipped outcome."""

    service = FakeDocumentIndexingService(
        DocumentIndexingResult(
            status=DocumentIndexingStatus.SKIPPED,
            chunks_created=0,
            chunks_embedded=0,
            chunks_indexed=0,
            duration_seconds=0.01,
        )
    )
    client = create_client(tmp_path, service)

    response = upload(
        client,
        [
            (
                "files",
                ("empty.txt", b"", "text/plain"),
            )
        ],
    )

    assert response.status_code == 200

    body = response.json()

    assert body["skipped_count"] == 1
    assert body["files"][0]["status"] == "skipped"


def test_too_many_files_returns_request_level_422(
    tmp_path: Path,
) -> None:
    """The file-count limit rejects the multipart request as a whole."""

    service = FakeDocumentIndexingService()
    client = create_client(
        tmp_path,
        service,
        max_upload_files=1,
    )

    response = upload(
        client,
        [
            (
                "files",
                ("first.txt", b"first", "text/plain"),
            ),
            (
                "files",
                ("second.txt", b"second", "text/plain"),
            ),
        ],
    )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "too_many_files"
    assert service.indexed_paths == []
    assert not (tmp_path / "documents").exists()


def test_empty_file_list_returns_request_level_422(
    tmp_path: Path,
) -> None:
    """An empty upload collection is rejected."""

    service = FakeDocumentIndexingService()
    client = create_client(tmp_path, service)

    response = client.post("/v1/documents")

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "missing_upload_files"
    assert service.indexed_paths == []
    assert not (tmp_path / "documents").exists()