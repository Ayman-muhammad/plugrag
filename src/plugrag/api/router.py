"""
HTTP routes for the PlugRAG API.

This module implements the HTTP boundary only.

Responsibilities:
    - Report process liveness and application readiness.
    - Validate incoming RAG query requests.
    - Translate HTTP requests into application requests.
    - Resolve application services and deployment defaults through
      FastAPI dependencies.
    - Invoke the application service.
    - Translate application results into public response DTOs.

The router must not construct infrastructure adapters, load models,
open vector databases, or read provider-specific configuration.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse

from plugrag.api.dependencies import (
    get_default_retrieval_limit,
    get_rag_orchestration_service,
)
from plugrag.api.mappers import to_rag_orchestration_request
from plugrag.api.response_mappers import to_rag_query_response
from plugrag.api.response_schemas import RAGQueryResponse
from plugrag.api.schemas import RAGQueryRequest
from plugrag.application.generation.rag_orchestration_service import (
    RAGOrchestrationService,
)

router = APIRouter()

# Define dependencies at module level to satisfy Ruff B008.
# FastAPI resolves these dependencies for each incoming request.
_rag_service_dependency = Depends(get_rag_orchestration_service)
_retrieval_limit_dependency = Depends(get_default_retrieval_limit)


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
            "description": "Application startup has not completed or shutdown is in progress."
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
        status_code=status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE,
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


__all__ = ["router"]
