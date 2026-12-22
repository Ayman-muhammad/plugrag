"""
Unit tests for PlugRAG request-scoped observability context.

These tests verify:
    - Default context state.
    - Setting and retrieving correlation identifiers.
    - Restoring previous context values.
    - Nested context isolation.
    - Input validation.
    - Isolation between asynchronous execution contexts.

Each test manages its own context tokens. This ensures the default
None state is tested independently and prevents fixture-provided
identifiers from masking context lifecycle defects.
"""

from __future__ import annotations

import asyncio

import pytest

from plugrag.observability.request_context import (
    get_correlation_id,
    reset_correlation_id,
    set_correlation_id,
)


class TestRequestContext:
    """Tests for correlation identifier context management."""

    def test_returns_none_without_active_context(self) -> None:
        """A fresh execution context must have no correlation identifier."""

        assert get_correlation_id() is None

    def test_sets_and_retrieves_correlation_id(self) -> None:
        """Setting a value must make it available in the current context."""

        token = set_correlation_id("request-123")

        try:
            assert get_correlation_id() == "request-123"
        finally:
            reset_correlation_id(token)

        assert get_correlation_id() is None

    def test_restores_previous_context_after_reset(self) -> None:
        """Resetting a nested context must restore its previous value."""

        original_token = set_correlation_id("outer-request")

        try:
            nested_token = set_correlation_id("inner-request")

            assert get_correlation_id() == "inner-request"

            reset_correlation_id(nested_token)

            assert get_correlation_id() == "outer-request"

        finally:
            reset_correlation_id(original_token)

        assert get_correlation_id() is None

    def test_reset_restores_default_context(self) -> None:
        """Resetting the first token must restore the default None value."""

        token = set_correlation_id("temporary-request")

        assert get_correlation_id() == "temporary-request"

        reset_correlation_id(token)

        assert get_correlation_id() is None

    @pytest.mark.parametrize(
        "correlation_id",
        [
            "",
            " ",
            "\t",
            "\n",
        ],
    )
    def test_rejects_empty_or_whitespace_identifiers(
        self,
        correlation_id: str,
    ) -> None:
        """Empty identifiers must never become active context values."""

        with pytest.raises(ValueError):
            set_correlation_id(correlation_id)

        assert get_correlation_id() is None

    @pytest.mark.parametrize(
        "correlation_id",
        [
            None,
            123,
            b"request-123",
            object(),
        ],
    )
    def test_rejects_non_string_identifiers(
        self,
        correlation_id: object,
    ) -> None:
        """Only string identifiers may enter the request context."""

        with pytest.raises(TypeError):
            set_correlation_id(correlation_id)  # type: ignore[arg-type]

        assert get_correlation_id() is None

    def test_accepts_non_empty_identifier_without_modifying_it(self) -> None:
        """
        Preserve the supplied identifier exactly.

        External format validation belongs to the API middleware,
        not this framework-independent context abstraction.
        """

        identifier = " request-123 "
        token = set_correlation_id(identifier)

        try:
            assert get_correlation_id() == identifier
        finally:
            reset_correlation_id(token)

        assert get_correlation_id() is None

    def test_async_tasks_have_independent_contexts(self) -> None:
        """Concurrent asynchronous tasks must not leak identifiers."""

        async def read_identifier(identifier: str) -> str | None:
            token = set_correlation_id(identifier)

            try:
                await asyncio.sleep(0)
                return get_correlation_id()
            finally:
                reset_correlation_id(token)

        async def run_concurrent_tasks() -> list[str | None]:
            return await asyncio.gather(
                read_identifier("request-a"),
                read_identifier("request-b"),
                read_identifier("request-c"),
            )

        results = asyncio.run(run_concurrent_tasks())

        assert results == [
            "request-a",
            "request-b",
            "request-c",
        ]

        assert get_correlation_id() is None


__all__ = ["TestRequestContext"]
