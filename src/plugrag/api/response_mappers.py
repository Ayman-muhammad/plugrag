"""
Mapping functions from application-level RAG results to public API responses.

This module is the outbound translation boundary between PlugRAG's
application contracts and its public HTTP response schemas.

Architectural responsibilities:
    - Preserve the outcome and artifacts of each RAG pipeline stage.
    - Preserve original retrieval positions for selected and excluded evidence.
    - Convert immutable domain metadata into JSON-compatible structures.
    - Expose partial generation output when generation is incomplete.
    - Sanitize operational failures before exposing them over HTTP.

Security rules:
    - Never expose rendered prompts or assembled context.
    - Never expose raw exception messages or provider diagnostics.
    - Never expose infrastructure configuration.
    - Do not invent token usage when the provider did not report it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import cast

from pydantic import JsonValue

from plugrag.api.response_schemas import (
    ContextAccountingResponse,
    EvidenceResponse,
    ExcludedEvidenceResponse,
    FailureResponse,
    GenerationMetadataResponse,
    GenerationUsageResponse,
    RAGQueryResponse,
)
from plugrag.application.context.context_assembly_result import (
    ContextAssemblyResult,
)
from plugrag.application.generation.generation_result import (
    GenerationResult,
)
from plugrag.application.generation.rag_execution_status import (
    RAGExecutionStatus,
)
from plugrag.application.generation.rag_result import RAGResult


def _to_json_value(value: object, *, path: str = "metadata") -> JsonValue:
    """
    Convert recursively frozen metadata into ordinary JSON-compatible data.

    RetrievedEvidence freezes mappings as read-only mapping proxies and
    sequences as tuples. Those types are appropriate for immutable
    application contracts but should not leak into the public response.

    Unsupported values and non-finite floating-point values are rejected
    rather than silently stringified or discarded.
    """

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"Non-finite floating-point value encountered at {path}."
            )
        return value

    if isinstance(value, Mapping):
        converted: dict[str, JsonValue] = {}

        for key, nested_value in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"Metadata key at {path} must be a string."
                )

            converted[key] = _to_json_value(
                nested_value,
                path=f"{path}.{key}",
            )

        return converted

    if isinstance(value, (tuple, list)):
        return [
            _to_json_value(nested_value, path=f"{path}[{index}]")
            for index, nested_value in enumerate(value)
        ]

    raise TypeError(
        f"Unsupported metadata value at {path}: "
        f"{type(value).__name__}."
    )


def _map_context(
    context: ContextAssemblyResult,
) -> tuple[
    ContextAccountingResponse,
    list[EvidenceResponse],
    list[ExcludedEvidenceResponse],
]:
    """Translate context accounting and its evidence classifications."""

    accounting = ContextAccountingResponse(
        token_count=context.token_count,
        max_tokens=context.max_tokens,
        counter_id=context.counter_id,
        is_exact=context.is_exact,
        retrieved_count=context.retrieved_count,
        selected_count=context.selected_count,
        excluded_count=context.excluded_count,
    )

    evidence = [
        EvidenceResponse(
            chunk_id=item.evidence.chunk_id,
            document_id=item.evidence.document_id,
            source=item.evidence.source,
            content=item.evidence.content,
            score=item.evidence.score,
            chunk_index=item.evidence.chunk_index,
            start_char=item.evidence.start_char,
            end_char=item.evidence.end_char,
            retrieval_position=item.retrieval_position,
            metadata=cast(
                dict[str, JsonValue],
                _to_json_value(item.evidence.metadata),
            ),
        )
        for item in context.selected_evidence
    ]

    excluded_evidence = [
        ExcludedEvidenceResponse(
            chunk_id=item.chunk_id,
            retrieval_position=item.retrieval_position,
            reason=item.reason.value,
            token_count=item.token_count,
        )
        for item in context.excluded_evidence
    ]

    return accounting, evidence, excluded_evidence


def _map_generation(
    generation: GenerationResult,
) -> tuple[GenerationMetadataResponse, str | None]:
    """
    Translate generation outcome and return its answer separately.

    A failed generation has no response text or successful provider
    metadata. An incomplete generation retains its partial answer.
    """

    response = generation.response

    if response is None:
        return (
            GenerationMetadataResponse(
                status="failed",
                duration_ms=generation.duration_ms,
            ),
            None,
        )

    usage = None

    if response.usage is not None:
        usage = GenerationUsageResponse(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    metadata = GenerationMetadataResponse(
        status=generation.status.value,
        duration_ms=generation.duration_ms,
        model_name=response.model_name,
        completion_status=response.completion_status.value,
        finish_reason=response.finish_reason,
        usage=usage,
    )

    return metadata, response.text


def _map_failure(result: RAGResult) -> FailureResponse:
    """
    Build a sanitized public failure description.

    RAGResult validation guarantees that FAILED outcomes have a failure
    stage and internal diagnostics. Only the stable stage is exposed.
    """

    if result.failure_stage is None:
        raise ValueError(
            "A failed RAG result must contain a failure stage."
        )

    return FailureResponse(stage=result.failure_stage.value)


def to_rag_query_response(result: RAGResult) -> RAGQueryResponse:
    """
    Translate an application RAG result into its public API response.

    The mapper preserves successfully completed upstream artifacts when
    a later stage fails. It does not serialize internal application
    models directly.

    Args:
        result:
            Validated immutable outcome of a RAG orchestration attempt.

    Returns:
        A validated public response DTO suitable for FastAPI serialization.

    Raises:
        TypeError:
            If the supplied object is not an application RAGResult.

        ValueError:
            If an unsupported or internally inconsistent mapping state
            is encountered.
    """

    if not isinstance(result, RAGResult):
        raise TypeError("result must be a RAGResult instance.")

    context_response = None
    evidence_response: list[EvidenceResponse] = []
    excluded_response: list[ExcludedEvidenceResponse] = []

    if result.context_assembly is not None:
        (
            context_response,
            evidence_response,
            excluded_response,
        ) = _map_context(result.context_assembly)

    generation_response = None
    answer = None

    if result.generation is not None:
        generation_response, answer = _map_generation(result.generation)

    status = result.status.value

    failure = (
        _map_failure(result)
        if result.status is RAGExecutionStatus.FAILED
        else None
    )

    return RAGQueryResponse(
        status=status,
        duration_ms=result.duration_ms,
        answer=answer,
        generation=generation_response,
        evidence=evidence_response,
        excluded_evidence=excluded_response,
        context=context_response,
        failure=failure,
    )


__all__ = [
    "to_rag_query_response",
]
