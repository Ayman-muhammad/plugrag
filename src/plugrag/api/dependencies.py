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
    "get_rag_orchestration_service",
]
