"""
Public application-level generation and RAG orchestration contracts.

This package exposes:

- Generation execution results.
- Overall RAG execution statuses.
- RAG failure-stage identifiers.
- Immutable results for complete RAG orchestration attempts.

These contracts remain independent of infrastructure providers.
"""

from plugrag.application.generation.generation_result import (
    GenerationResult,
    GenerationStatus,
)
from plugrag.application.generation.rag_execution_status import (
    RAGExecutionStatus,
)
from plugrag.application.generation.rag_failure_stage import (
    RAGFailureStage,
)
from plugrag.application.generation.rag_result import RAGResult

__all__ = [
    "GenerationResult",
    "GenerationStatus",
    "RAGExecutionStatus",
    "RAGFailureStage",
    "RAGResult",
]
