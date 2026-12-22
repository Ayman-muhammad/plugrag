"""
Request-scoped observability context for PlugRAG.

This module provides correlation identifiers through Python's
ContextVar mechanism.

Context variables isolate values across concurrent asynchronous
execution contexts, preventing one request's identifier from leaking
into another request's logs.

Architectural boundaries:
    - Uses only Python standard-library modules.
    - Does not depend on FastAPI or other web frameworks.
    - Does not generate identifiers.
    - Does not validate external identifiers.
    - Does not configure logging.
    - Exposes explicit context access and lifecycle operations.

The API middleware is responsible for validating or generating
correlation identifiers and managing their lifecycle.
"""

from __future__ import annotations

from contextvars import ContextVar, Token

# A missing identifier is represented by None rather than an invented
# default. This makes requests outside an established request context
# distinguishable from requests carrying a valid correlation ID.
_correlation_id: ContextVar[str | None] = ContextVar(
    "plugrag_correlation_id",
    default=None,
)


def get_correlation_id() -> str | None:
    """
    Return the correlation identifier for the current execution context.

    Returns:
        The active request correlation identifier, or None when no
        request correlation context has been established.
    """

    return _correlation_id.get()


def set_correlation_id(correlation_id: str) -> Token[str | None]:
    """
    Set the correlation identifier for the current execution context.

    The returned token must be retained and passed to
    `reset_correlation_id` when the context scope ends.

    Args:
        correlation_id:
            The validated identifier to associate with the current
            execution context.

    Returns:
        A ContextVar token that restores the previous context value.

    Raises:
        TypeError:
            If the identifier is not a string.

        ValueError:
            If the identifier is empty or contains only whitespace.
    """

    if not isinstance(correlation_id, str):
        raise TypeError("correlation_id must be a string.")

    if not correlation_id.strip():
        raise ValueError("correlation_id must not be empty.")

    return _correlation_id.set(correlation_id)


def reset_correlation_id(token: Token[str | None]) -> None:
    """
    Restore the correlation context to its previous value.

    Resetting with the original token is important for nested contexts
    and prevents request identifiers from leaking after request
    processing completes.

    Args:
        token:
            The token returned by `set_correlation_id`.
    """

    _correlation_id.reset(token)


__all__ = [
    "get_correlation_id",
    "reset_correlation_id",
    "set_correlation_id",
]