"""PlugRAG Python package."""
"""
Embedding infrastructure adapters.

This package provides concrete implementations of the
domain-level TextEmbedder contract.
"""

from plugrag.infrastructure.embeddings.sentence_transformer import (
    SentenceTransformerEmbedder,
)

__all__ = [
    "SentenceTransformerEmbedder",
]