"""
HTTP routes for the PlugRAG API.

This module implements the HTTP boundary only.

Responsibilities:
    - Report process liveness and application readiness.
    - Validate incoming RAG query requests.
    - Translate HTTP requests into application requests.
    - Resolve application services and deployment defaults through
      FastAPI dependencies.
    - Invoke application services.
    - Translate application results into public response DTOs.
    - Validate, persist, and index uploaded documents.
    - Expose document lifecycle operations through application services.

The router must not construct infrastructure adapters, load models,
open vector databases, or read provider-specific configuration.
"""

from __future__ import annotations

import logging
from contextlib import suppress
from pathlib import Path
from time import perf_counter
from typing import BinaryIO
from uuid import uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from plugrag.api.dependencies import (
    get_default_retrieval_limit,
    get_document_indexing_service,
    get_rag_orchestration_service,
    get_supported_document_extensions,
    get_upload_settings,
    get_vector_store_service,
)
from plugrag.api.mappers import to_rag_orchestration_request
from plugrag.api.response_mappers import to_rag_query_response
from plugrag.api.response_schemas import (
    DocumentUploadErrorResponse,
    DocumentUploadFileResponse,
    DocumentUploadResponse,
    RAGQueryResponse,
)
from plugrag.api.schemas import RAGQueryRequest
from plugrag.application.generation.rag_orchestration_service import (
    RAGOrchestrationService,
)
from plugrag.application.ingestion.document_indexing_result import (
    DocumentIndexingResult,
    DocumentIndexingStatus,
)
from plugrag.application.ingestion.document_indexing_service import (
    DocumentIndexingService,
)
from plugrag.application.retrieval.vector_store_service import (
    VectorStoreService,
)
from plugrag.config.settings import Settings
from plugrag.domain.exceptions import VectorStoreError

logger = logging.getLogger(__name__)

router = APIRouter()

_UPLOAD_CHUNK_SIZE = 1024 * 1024

# Define dependencies at module level to satisfy Ruff B008.
# FastAPI resolves these dependencies for each incoming request.
_rag_service_dependency = Depends(get_rag_orchestration_service)
_vector_store_service_dependency = Depends(get_vector_store_service)
_retrieval_limit_dependency = Depends(get_default_retrieval_limit)
_document_indexing_service_dependency = Depends(
    get_document_indexing_service
)
_upload_settings_dependency = Depends(get_upload_settings)
_supported_extensions_dependency = Depends(
    get_supported_document_extensions
)

# An empty default lets the route return its own structured 422 response
# when the multipart request contains no files.
_upload_files_dependency = File(default=[])


class _UploadTooLarge(Exception):
    """Raised when a streamed file exceeds its configured size limit."""


class _UploadStorageFailure(Exception):
    """Raised when an uploaded file cannot be persisted safely."""


def _open_storage_file(
    directory: Path,
    extension: str,
) -> tuple[Path, BinaryIO]:
    """Create the storage directory and exclusively open a UUID file."""

    directory.mkdir(parents=True, exist_ok=True)

    stored_path = directory / f"{uuid4().hex}{extension}"
    storage_file = stored_path.open("xb")

    return stored_path, storage_file


def _write_storage_chunk(
    storage_file: BinaryIO,
    chunk: bytes,
) -> None:
    """Write one bounded upload chunk."""

    storage_file.write(chunk)


def _close_storage_file(storage_file: BinaryIO) -> None:
    """Flush and close a completed storage file."""

    storage_file.flush()
    storage_file.close()


def _remove_storage_file(stored_path: Path) -> None:
    """Remove a stored upload if it exists."""

    stored_path.unlink(missing_ok=True)


async def _store_upload(
    upload: UploadFile,
    *,
    directory: Path,
    extension: str,
    max_file_bytes: int,
) -> Path:
    """
    Stream one upload into a UUID-named file.

    The file is never read entirely into memory. Partial files are
    removed when the upload exceeds its limit or storage fails.
    """

    stored_path: Path | None = None
    storage_file: BinaryIO | None = None
    completed = False
    total_bytes = 0

    try:
        stored_path, storage_file = await run_in_threadpool(
            _open_storage_file,
            directory,
            extension,
        )

        while True:
            chunk = await upload.read(_UPLOAD_CHUNK_SIZE)

            if not chunk:
                break

            total_bytes += len(chunk)

            if total_bytes > max_file_bytes:
                raise _UploadTooLarge

            await run_in_threadpool(
                _write_storage_chunk,
                storage_file,
                chunk,
            )

        await run_in_threadpool(
            _close_storage_file,
            storage_file,
        )
        storage_file = None
        completed = True

        return stored_path

    except _UploadTooLarge:
        raise

    except Exception:  # noqa: BLE001
        # Do not expose filesystem or upload-stream exception details.
        raise _UploadStorageFailure from None

    finally:
        # Cleanup is best-effort. A cleanup failure must not replace
        # the original upload outcome.
        if storage_file is not None:
            with suppress(Exception):
                await run_in_threadpool(storage_file.close)

        if not completed and stored_path is not None:
            with suppress(Exception):
                await run_in_threadpool(
                    _remove_storage_file,
                    stored_path,
                )


def _display_filename(upload: UploadFile) -> str:
    """
    Return a display-only filename without client-supplied path segments.

    Both POSIX and Windows separators are normalized before extracting
    the basename. This value is never used to construct a storage path.
    """

    original_filename = upload.filename or ""
    normalized_filename = original_filename.replace("\\", "/")
    filename = Path(normalized_filename).name

    return filename or "unnamed"


def _rejected_file(
    filename: str,
    *,
    code: str,
    message: str,
    duration_ms: float,
) -> DocumentUploadFileResponse:
    """Build a sanitized response for a rejected upload."""

    return DocumentUploadFileResponse(
        filename=filename,
        status="rejected",
        chunks_created=0,
        chunks_embedded=0,
        chunks_indexed=0,
        duration_ms=duration_ms,
        error=DocumentUploadErrorResponse(
            code=code,
            message=message,
        ),
    )


def _failed_file(
    filename: str,
    *,
    code: str,
    message: str,
    duration_ms: float,
    chunks_created: int = 0,
    chunks_embedded: int = 0,
    chunks_indexed: int = 0,
) -> DocumentUploadFileResponse:
    """Build a sanitized response for a failed upload or indexing operation."""

    return DocumentUploadFileResponse(
        filename=filename,
        status="failed",
        chunks_created=chunks_created,
        chunks_embedded=chunks_embedded,
        chunks_indexed=chunks_indexed,
        duration_ms=duration_ms,
        error=DocumentUploadErrorResponse(
            code=code,
            message=message,
        ),
    )


def _to_upload_file_response(
    filename: str,
    result: DocumentIndexingResult,
    *,
    duration_ms: float,
) -> DocumentUploadFileResponse:
    """Translate an application indexing result into its public DTO."""

    if result.status is DocumentIndexingStatus.INDEXED:
        return DocumentUploadFileResponse(
            filename=filename,
            status="indexed",
            chunks_created=result.chunks_created,
            chunks_embedded=result.chunks_embedded,
            chunks_indexed=result.chunks_indexed,
            duration_ms=duration_ms,
        )

    if result.status is DocumentIndexingStatus.PARTIAL_SUCCESS:
        return DocumentUploadFileResponse(
            filename=filename,
            status="partial_success",
            chunks_created=result.chunks_created,
            chunks_embedded=result.chunks_embedded,
            chunks_indexed=result.chunks_indexed,
            duration_ms=duration_ms,
        )

    if result.status is DocumentIndexingStatus.SKIPPED:
        return DocumentUploadFileResponse(
            filename=filename,
            status="skipped",
            chunks_created=result.chunks_created,
            chunks_embedded=result.chunks_embedded,
            chunks_indexed=result.chunks_indexed,
            duration_ms=duration_ms,
        )

    return _failed_file(
        filename,
        code="indexing_failed",
        message="The file could not be indexed.",
        duration_ms=duration_ms,
        chunks_created=result.chunks_created,
        chunks_embedded=result.chunks_embedded,
        chunks_indexed=result.chunks_indexed,
    )


def _build_upload_response(
    files: list[DocumentUploadFileResponse],
) -> DocumentUploadResponse:
    """Build aggregate upload counts from the individual file outcomes."""

    return DocumentUploadResponse(
        total_files=len(files),
        indexed_count=sum(item.status == "indexed" for item in files),
        partial_success_count=sum(
            item.status == "partial_success" for item in files
        ),
        skipped_count=sum(item.status == "skipped" for item in files),
        failed_count=sum(item.status == "failed" for item in files),
        rejected_count=sum(item.status == "rejected" for item in files),
        files=files,
    )


@router.get(
    "/health",
    status_code=status.HTTP_200_OK,
    tags=["health"],
    summary="Check API process health",
)
def health_check() -> dict[str, str]:
    """Report whether the HTTP application process is responding.

    This endpoint intentionally does not claim that application
    initialization or downstream infrastructure dependencies are ready.
    """

    return {
        "status": "healthy",
        "service": "plugrag-api",
    }


@router.get(
    "/ready",
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": (
                "Application startup has not completed or shutdown is in progress."
            )
        }
    },
    tags=["health"],
    summary="Check application readiness",
)
def readiness_check(request: Request) -> JSONResponse:
    """Report whether application startup completed successfully.

    Readiness is determined exclusively by the lifecycle state published
    by the application factory.

    This endpoint deliberately performs no network calls, model
    operations, database queries, or provider-specific checks. External
    dependency availability is reported separately from application
    readiness.

    An application created without entering its lifespan is considered
    not ready.
    """

    is_ready = getattr(request.app.state, "is_ready", False) is True

    return JSONResponse(
        status_code=(
            status.HTTP_200_OK
            if is_ready
            else status.HTTP_503_SERVICE_UNAVAILABLE
        ),
        content={
            "status": "ready" if is_ready else "not_ready",
            "service": "plugrag-api",
        },
    )


@router.post(
    "/v1/rag/query",
    response_model=RAGQueryResponse,
    status_code=status.HTTP_200_OK,
    tags=["rag"],
    summary="Execute a retrieval-augmented generation query",
)
def execute_rag_query(
    request: RAGQueryRequest,
    service: RAGOrchestrationService = _rag_service_dependency,
    default_retrieval_limit: int = _retrieval_limit_dependency,
) -> RAGQueryResponse:
    """Execute one RAG query through the application service.

    The configured retrieval default is used when the client omits
    ``retrieval_limit`` or explicitly supplies null. A positive limit
    explicitly supplied by the client takes precedence.

    Recognized operational failures are already represented by
    structured RAGResult instances. Unexpected programming errors
    deliberately propagate to FastAPI's normal server-error handling.
    """

    application_request = to_rag_orchestration_request(
        request,
        default_retrieval_limit=default_retrieval_limit,
    )

    result = service.execute(application_request)

    return to_rag_query_response(result)


@router.post(
    "/v1/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_200_OK: {
            "description": (
                "Every submitted file has an independent processing outcome."
            )
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": (
                "The multipart request is malformed, contains no files, "
                "or exceeds the configured file-count limit."
            )
        },
        status.HTTP_413_CONTENT_TOO_LARGE: {
            "description": "The complete upload request exceeds its byte limit."
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Document upload dependencies are unavailable."
        },
    },
    tags=["documents"],
    summary="Upload and index one or more documents",
)
async def upload_documents(
    files: list[UploadFile] = _upload_files_dependency,
    indexing_service: DocumentIndexingService = (
        _document_indexing_service_dependency
    ),
    settings: Settings = _upload_settings_dependency,
    supported_extensions: tuple[str, ...] = (
        _supported_extensions_dependency
    ),
) -> DocumentUploadResponse:
    """
    Persist and index uploaded documents independently.

    Request-wide byte limits are enforced by upload middleware before
    the route receives the request body.

    This route enforces file-count and per-file limits. It stores each
    supported upload under a UUID-based filename and delegates indexing
    to the application service.

    Unsupported and oversized files are rejected individually. A
    failure processing one file does not prevent subsequent files from
    being processed.

    If an unexpected exception escapes the application service, the
    stored source file is retained. The API cannot safely determine
    whether vector persistence partially succeeded, so it must not
    independently delete the recovery artifact.
    """

    results: list[DocumentUploadFileResponse] = []

    try:
        if not files:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "code": "missing_upload_files",
                    "message": "At least one file must be uploaded.",
                },
            )

        if len(files) > settings.max_upload_files:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "code": "too_many_files",
                    "message": (
                        "The request exceeds the maximum number "
                        "of files allowed."
                    ),
                },
            )

        storage_directory = settings.document_storage_directory
        max_file_bytes = settings.max_upload_file_bytes
        normalized_extensions = frozenset(supported_extensions)

        for upload in files:
            file_started_at = perf_counter()
            filename = _display_filename(upload)
            extension = Path(filename).suffix.lower()

            if extension not in normalized_extensions:
                results.append(
                    _rejected_file(
                        filename,
                        code="unsupported_file_type",
                        message="This file type is not supported.",
                        duration_ms=(
                            perf_counter() - file_started_at
                        ) * 1000,
                    )
                )
                continue

            try:
                stored_path = await _store_upload(
                    upload,
                    directory=storage_directory,
                    extension=extension,
                    max_file_bytes=max_file_bytes,
                )

            except _UploadTooLarge:
                results.append(
                    _rejected_file(
                        filename,
                        code="file_too_large",
                        message=(
                            "The file exceeds the per-file upload size limit."
                        ),
                        duration_ms=(
                            perf_counter() - file_started_at
                        ) * 1000,
                    )
                )
                continue

            except _UploadStorageFailure:
                results.append(
                    _failed_file(
                        filename,
                        code="storage_failed",
                        message="The file could not be stored.",
                        duration_ms=(
                            perf_counter() - file_started_at
                        ) * 1000,
                    )
                )
                continue

            try:
                indexing_result = await run_in_threadpool(
                    indexing_service.index_file,
                    stored_path,
                )

            except Exception as error:  # noqa: BLE001
                # The application service normally represents operational
                # failures in DocumentIndexingResult. If an unexpected
                # exception escapes, retain the source file: vector
                # persistence may have partially succeeded.
                logger.warning(
                    (
                        "Document indexing raised an unexpected exception; "
                        "the original source file was retained for recovery."
                    ),
                    extra={
                        "event": "document_indexing_unexpected_exception",
                        "error_type": type(error).__name__,
                        "stored_filename": stored_path.name,
                    },
                )

                results.append(
                    _failed_file(
                        filename,
                        code="indexing_failed",
                        message="The file could not be indexed.",
                        duration_ms=(
                            perf_counter() - file_started_at
                        ) * 1000,
                    )
                )
                continue

            results.append(
                _to_upload_file_response(
                    filename,
                    indexing_result,
                    duration_ms=(
                        perf_counter() - file_started_at
                    ) * 1000,
                )
            )

        return _build_upload_response(results)

    finally:
        # Attempt to close every upload even if an earlier close fails.
        # This is resource cleanup, so ordinary close errors are suppressed.
        for upload in files:
            with suppress(Exception):
                await upload.close()


@router.delete(
    "/v1/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses={
        status.HTTP_204_NO_CONTENT: {
            "description": (
                "Document deletion completed. The response is also returned "
                "when the document ID does not exist."
            )
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "description": "The document ID is invalid."
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Document storage is temporarily unavailable."
        },
    },
    tags=["documents"],
    summary="Delete a document and all of its indexed chunks",
)
def delete_document(
    document_id: str,
    service: VectorStoreService = _vector_store_service_dependency,
) -> Response:
    """Delete every indexed chunk belonging to one document.

    Deletion is idempotent: an unknown document ID is treated as an
    already-completed deletion and returns HTTP 204.

    The application service owns identifier validation and delegates
    deletion to the configured vector-store implementation.

    Recognized storage failures are translated into a sanitized HTTP
    response. Internal exception messages and provider diagnostics
    are never exposed to API clients.
    """

    if not document_id.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "invalid_document_id",
                "message": "The document ID cannot be blank.",
            },
        )

    try:
        service.delete_document(document_id)
    except VectorStoreError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "document_deletion_unavailable",
                "message": (
                    "The document could not be deleted because storage "
                    "is temporarily unavailable."
                ),
            },
        ) from None

    return Response(status_code=status.HTTP_204_NO_CONTENT)


__all__ = ["router"]
