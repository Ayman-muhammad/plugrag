"""Pipeline stages that can produce an operational RAG failure."""

from enum import Enum


class RAGFailureStage(str, Enum):
    """Stage at which an operational RAG failure occurred."""

    RETRIEVAL = "retrieval"
    CONTEXT_ASSEMBLY = "context_assembly"
    PROMPT_CONSTRUCTION = "prompt_construction"
    GENERATION = "generation"
