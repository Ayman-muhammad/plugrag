"""
Mapping functions between the public PlugRAG HTTP contract and application
request models.

This module is the translation boundary between Pydantic API schemas and
the provider-independent application/domain contracts.

Architectural rules:
    - Application and domain layers must never import API schemas.
    - API schemas must not be passed beyond this boundary.
    - No infrastructure adapters or provider configuration belong here.
    - The application request remains responsible for its own validation
      and defensive copying of mutable input data.

Retrieval limit policy:
    - The deployment supplies the default retrieval limit.
    - An explicit HTTP request limit takes precedence.
    - The resolved value is always a positive integer.
"""

from __future__ import annotations

from plugrag.api.schemas import RAGQueryRequest
from plugrag.application.generation.rag_orchestration_request import (
    RAGOrchestrationRequest,
)
from plugrag.domain.models.vector_search_filter import VectorSearchFilter


def _resolve_retrieval_limit(
    requested_limit: int | None,
    default_retrieval_limit: int,
) -> int:
    """
    Resolve the effective retrieval limit.

    The HTTP request may omit its limit. In that case, the deployment
    configuration supplies the value.

    Both values are validated defensively because this mapper is an
    architectural boundary and may be called outside FastAPI.

    Args:
        requested_limit:
            Optional limit supplied by the HTTP client.

        default_retrieval_limit:
            Positive deployment-configured fallback.

    Returns:
        The explicit request limit when provided; otherwise the
        deployment-configured default.

    Raises:
        TypeError:
            If either supplied value is not an integer or is a boolean.

        ValueError:
            If either supplied value is not positive.
    """

    if (
        isinstance(default_retrieval_limit, bool)
        or not isinstance(default_retrieval_limit, int)
    ):
        raise TypeError(
            "default_retrieval_limit must be an integer."
        )

    if default_retrieval_limit <= 0:
        raise ValueError(
            "default_retrieval_limit must be greater than zero."
        )

    if requested_limit is None:
        return default_retrieval_limit

    if isinstance(requested_limit, bool) or not isinstance(
        requested_limit,
        int,
    ):
        raise TypeError(
            "requested retrieval_limit must be an integer or None."
        )

    if requested_limit <= 0:
        raise ValueError(
            "requested retrieval_limit must be greater than zero."
        )

    return requested_limit


def to_rag_orchestration_request(
    request: RAGQueryRequest,
    *,
    default_retrieval_limit: int,
) -> RAGOrchestrationRequest:
    """
    Translate a validated HTTP request into an application request.

    The public ``filters`` field is translated into the domain-level
    ``search_filter`` contract. An absent filter remains ``None``.

    The effective retrieval limit is resolved using the deployment
    default unless the HTTP client explicitly supplies an override.

    All query-specific retrieval and generation options are preserved.
    Provider selection, model configuration, and infrastructure settings
    are intentionally not accepted from the HTTP request.

    Args:
        request:
            Validated public HTTP request.

        default_retrieval_limit:
            Positive retrieval default supplied by application
            configuration.

    Returns:
        A provider-independent application request.

    Raises:
        TypeError:
            If the request or retrieval limit has an invalid type.

        ValueError:
            If the configured or requested retrieval limit is invalid.
    """

    if not isinstance(request, RAGQueryRequest):
        raise TypeError("request must be a RAGQueryRequest instance.")

    retrieval_limit = _resolve_retrieval_limit(
        requested_limit=request.retrieval_limit,
        default_retrieval_limit=default_retrieval_limit,
    )

    search_filter: VectorSearchFilter | None = None

    if request.filters is not None:
        search_filter = VectorSearchFilter(
            source=request.filters.source,
            document_id=request.filters.document_id,
            metadata=request.filters.metadata,
        )

    return RAGOrchestrationRequest(
        query=request.query,
        retrieval_limit=retrieval_limit,
        search_filter=search_filter,
        min_score=request.min_score,
        prompt_variables=request.prompt_variables,
        temperature=request.temperature,
        max_output_tokens=request.max_output_tokens,
        timeout_seconds=request.timeout_seconds,
    )


__all__ = [
    "to_rag_orchestration_request",
]
