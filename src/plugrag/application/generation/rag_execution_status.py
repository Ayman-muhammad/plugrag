"""Overall execution states for an application-level RAG operation."""

from enum import Enum


class RAGExecutionStatus(str, Enum):
    """Final outcome of one RAG orchestration attempt."""

    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    NO_EVIDENCE = "no_evidence"
    FAILED = "failed"
