
"""Shared operational exceptions for PlugRAG.

These exceptions represent failures of external capabilities required
by PlugRAG, rather than invalid input or programming defects.

The domain owns this technology-independent failure vocabulary.
Infrastructure adapters translate recognized third-party operational
failures into these types.
"""


class PlugRAGOperationalError(RuntimeError):
    """Base class for recognized operational failures in PlugRAG."""


class EmbeddingProviderError(PlugRAGOperationalError):
    """Raised when an embedding provider cannot complete an operation."""


class VectorStoreError(PlugRAGOperationalError):
    """Raised when a vector store cannot complete an operation."""
