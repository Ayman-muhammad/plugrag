"""
Public application-level generation exports.

This package exposes the application models that describe the outcome
of text-generation operations.
"""

from plugrag.application.generation.generation_result import (
    GenerationResult,
    GenerationStatus,
)

__all__ = [
    "GenerationResult",
    "GenerationStatus",
]
