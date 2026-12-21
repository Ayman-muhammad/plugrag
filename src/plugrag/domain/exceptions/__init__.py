"""Domain-level exceptions exposed by PlugRAG."""

from plugrag.domain.exceptions.operational import (
    EmbeddingProviderError,
    PlugRAGOperationalError,
    VectorStoreError,
)

__all__ = [
    "EmbeddingProviderError",
    "PlugRAGOperationalError",
    "VectorStoreError",
]
