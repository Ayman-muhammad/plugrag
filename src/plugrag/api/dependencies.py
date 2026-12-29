"""
FastAPI dependencies for the PlugRAG HTTP interface.

Dependencies retrieve application-level services and resolved runtime
configuration from FastAPI application state.

Architectural rules:
    - Dependencies do not construct application services.
    - Dependencies do not instantiate infrastructure adapters.
    - Dependencies do not load configuration from environment variables.
    - Runtime dependencies must be supplied by the application composition
      root before requests are served.
"""

from __future__ import annotations

from typing import cast

from fastapi import HTTPException, Request, status

from plugrag.application.generation.rag_orchestration_service import (
    RAGOrchestrationService,
)
from plugrag.application.ingestion.document_indexing_service import (
    DocumentIndexingService,
)
from plugrag.application.ingestion.loader_registry import (
    DocumentLoaderRegistry,
)
from plugrag.application.retrieval.vector_store_service import (
    VectorStoreService,
)
from plugrag.config.settings import Settings


def get_rag_orchestration_service(
    request: Request,
) -> RAGOrchestrationService:
    """
    Retrieve the composed RAG orchestration service.

    The application factory is responsible for creating the service and
    assigning it to ``app.state.rag_orchestration_service`` during startup.

    Args:
        request:
            Current FastAPI request.

    Returns:
        The application-scoped RAG orchestration service.

    Raises:
        HTTPException:
            HTTP 503 when the service has not been composed or is invalid.
    """

    service = getattr(
        request.app.state,
        "rag_orchestration_service",
        None,
    )

    if not isinstance(service, RAGOrchestrationService):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "rag_service_unavailable",
                "message": "The RAG service is not available.",
            },
        )

    return cast(RAGOrchestrationService, service)


def get_vector_store_service(
    request: Request,
) -> VectorStoreService:
    """
    Retrieve the composed application-level vector-store service.

    The application factory publishes the production container through
    ``app.state.container``. The container owns the VectorStoreService
    used by both retrieval and document lifecycle operations.

    The API dependency deliberately retrieves the application service
    rather than exposing the underlying infrastructure adapter.

    Args:
        request:
            Current FastAPI request.

    Returns:
        The application-scoped vector-store service.

    Raises:
        HTTPException:
            HTTP 503 when the container or service is unavailable.
    """

    container = getattr(
        request.app.state,
        "container",
        None,
    )

    service = getattr(
        container,
        "vector_store_service",
        None,
    )

    if not isinstance(service, VectorStoreService):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "vector_store_service_unavailable",
                "message": "The document service is not available.",
            },
        )

    return cast(VectorStoreService, service)


def get_document_indexing_service(
    request: Request,
) -> DocumentIndexingService:
    """
    Retrieve the composed document-indexing application service.

    The service is owned by the application container and is composed
    during application startup. This dependency does not construct it
    or create document storage.

    Args:
        request:
            Current FastAPI request.

    Returns:
        The application-scoped document-indexing service.

    Raises:
        HTTPException:
            HTTP 503 when the container or service is unavailable.
    """

    container = getattr(
        request.app.state,
        "container",
        None,
    )

    service = getattr(
        container,
        "document_indexing_service",
        None,
    )

    if not isinstance(service, DocumentIndexingService):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "document_indexing_service_unavailable",
                "message": "The document-indexing service is not available.",
            },
        )

    return cast(DocumentIndexingService, service)


def get_upload_settings(request: Request) -> Settings:
    """
    Retrieve the validated application settings used by document uploads.

    Settings are resolved by the composition root and retained by the
    application container. This dependency does not read environment
    variables or create the configured document-storage directory.

    Args:
        request:
            Current FastAPI request.

    Returns:
        The application-scoped immutable Settings instance.

    Raises:
        HTTPException:
            HTTP 503 when the container or settings are unavailable.
    """

    container = getattr(
        request.app.state,
        "container",
        None,
    )

    settings = getattr(
        container,
        "settings",
        None,
    )

    if not isinstance(settings, Settings):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "upload_configuration_unavailable",
                "message": "The document-upload configuration is not available.",
            },
        )

    return cast(Settings, settings)


def get_supported_document_extensions(
    request: Request,
) -> tuple[str, ...]:
    """
    Retrieve supported document extensions from the composed loader registry.

    The API derives its upload validation rules from the same registry
    used by the ingestion pipeline. This avoids maintaining a separate,
    potentially inconsistent list of supported file types.

    Args:
        request:
            Current FastAPI request.

    Returns:
        A non-empty tuple of supported, normalized extensions.

    Raises:
        HTTPException:
            HTTP 503 when the registry is unavailable or invalid.
    """

    container = getattr(
        request.app.state,
        "container",
        None,
    )

    registry = getattr(
        container,
        "document_loader_registry",
        None,
    )

    if not isinstance(registry, DocumentLoaderRegistry):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "document_loader_registry_unavailable",
                "message": "Document upload is not available.",
            },
        )

    extensions = registry.supported_extensions

    if (
        not isinstance(extensions, tuple)
        or not extensions
        or any(
            not isinstance(extension, str)
            or not extension.startswith(".")
            or extension != extension.lower()
            for extension in extensions
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "document_loader_registry_unavailable",
                "message": "Document upload is not available.",
            },
        )

    return cast(tuple[str, ...], extensions)


def get_default_retrieval_limit(request: Request) -> int:
    """
    Retrieve the deployment-configured default retrieval limit.

    The composition root resolves this value from application settings
    and exposes it through ``app.state.retrieval_top_k``.

    Keeping the resolved integer in application state prevents the API
    layer from importing configuration implementation details or
    repeatedly reading environment variables.

    Args:
        request:
            Current FastAPI request.

    Returns:
        A positive integer representing the default retrieval limit.

    Raises:
        HTTPException:
            HTTP 503 when the configured value is missing or invalid.
    """

    retrieval_limit = getattr(
        request.app.state,
        "retrieval_top_k",
        None,
    )

    # bool is a subclass of int in Python, so reject it explicitly.
    if (
        isinstance(retrieval_limit, bool)
        or not isinstance(retrieval_limit, int)
        or retrieval_limit <= 0
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "retrieval_configuration_unavailable",
                "message": (
                    "The retrieval configuration is not available."
                ),
            },
        )

    return retrieval_limit


__all__ = [
    "get_default_retrieval_limit",
    "get_document_indexing_service",
    "get_rag_orchestration_service",
    "get_supported_document_extensions",
    "get_upload_settings",
    "get_vector_store_service",
]
