"""
Unit tests for the PlugRAG FastAPI application factory.

These tests verify application configuration and resource lifecycle
without constructing real infrastructure adapters.

Container construction is mocked so the tests do not require:
    - Downloaded embedding models.
    - Cached Hugging Face tokenizers.
    - A running Ollama server.
    - Qdrant initialization or persistent storage.

The tests exercise the FastAPI lifespan directly. This avoids coupling
the application-factory tests to HTTP client compatibility while still
testing the actual startup and shutdown lifecycle.
"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI

import plugrag.bootstrap.app as app_module
from plugrag.api.middleware import RequestCorrelationMiddleware
from plugrag.config.settings import Settings


def make_settings() -> Settings:
    """Create valid, isolated settings for application-factory tests."""
    return Settings()


def make_container(
    *,
    retrieval_top_k: int = 7,
) -> MagicMock:
    """
    Create a lightweight container substitute.

    The factory only requires the container to expose the application
    service, retrieval limit, and close operation.
    """

    return MagicMock(
        name="PlugRAGContainerMock",
        rag_orchestration_service=MagicMock(
            name="rag_orchestration_service"
        ),
        retrieval_top_k=retrieval_top_k,
    )


def assert_application_state_is_clear(app: FastAPI) -> None:
    """Verify that lifespan-owned state references have been removed."""

    assert not hasattr(app.state, "container")
    assert not hasattr(app.state, "rag_orchestration_service")
    assert not hasattr(app.state, "retrieval_top_k")


def test_create_app_returns_fastapi_application() -> None:
    """The factory must return a configured FastAPI application."""

    settings = make_settings()

    app = app_module.create_app(settings)

    assert isinstance(app, FastAPI)
    assert app.title == settings.app_name


def test_create_app_registers_expected_api_routes() -> None:
    """The application must expose the existing API router."""

    app = app_module.create_app(make_settings())

    openapi_paths = app.openapi()["paths"]

    assert "/health" in openapi_paths
    assert "get" in openapi_paths["/health"]

    assert "/v1/rag/query" in openapi_paths
    assert "post" in openapi_paths["/v1/rag/query"]


def test_create_app_registers_request_correlation_middleware() -> None:
    """Every application instance must register correlation middleware."""

    app = app_module.create_app(make_settings())

    registered_middleware = [
        middleware.cls
        for middleware in app.user_middleware
    ]

    assert RequestCorrelationMiddleware in registered_middleware


def test_explicit_settings_are_used_without_environment_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit settings must take precedence over environment loading."""

    settings = make_settings()

    def unexpected_environment_resolution() -> Settings:
        raise AssertionError(
            "Settings.from_env() must not run when settings are supplied."
        )

    monkeypatch.setattr(
        Settings,
        "from_env",
        classmethod(
            lambda cls: unexpected_environment_resolution()
        ),
    )

    app = app_module.create_app(settings)

    assert app.title == settings.app_name


def test_environment_settings_are_resolved_when_not_supplied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The factory must resolve settings when none are supplied."""

    settings = make_settings()
    from_env = MagicMock(return_value=settings)

    monkeypatch.setattr(
        Settings,
        "from_env",
        classmethod(lambda cls: from_env()),
    )

    app = app_module.create_app()

    from_env.assert_called_once_with()
    assert app.title == settings.app_name


def test_container_is_built_once_and_published_during_lifespan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup must build one container and publish its dependencies."""

    settings = make_settings()
    container = make_container(retrieval_top_k=9)
    build = MagicMock(return_value=container)

    monkeypatch.setattr(app_module, "build_container", build)

    app = app_module.create_app(settings)

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            build.assert_called_once_with(settings)

            assert app.state.container is container
            assert (
                app.state.rag_orchestration_service
                is container.rag_orchestration_service
            )
            assert app.state.retrieval_top_k == 9

            container.close.assert_not_called()

    asyncio.run(exercise_lifespan())

    container.close.assert_called_once_with()
    assert_application_state_is_clear(app)


def test_container_is_closed_when_lifespan_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normal shutdown must release the application container."""

    container = make_container()

    monkeypatch.setattr(
        app_module,
        "build_container",
        MagicMock(return_value=container),
    )

    app = app_module.create_app(make_settings())

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            assert app.state.container is container

    asyncio.run(exercise_lifespan())

    container.close.assert_called_once_with()
    assert_application_state_is_clear(app)


def test_application_state_is_cleared_when_container_close_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown errors must propagate without leaving stale app state."""

    container = make_container()
    container.close.side_effect = RuntimeError("Container shutdown failed")

    monkeypatch.setattr(
        app_module,
        "build_container",
        MagicMock(return_value=container),
    )

    app = app_module.create_app(make_settings())

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            assert app.state.container is container

    with pytest.raises(
        RuntimeError,
        match="Container shutdown failed",
    ):
        asyncio.run(exercise_lifespan())

    container.close.assert_called_once_with()
    assert_application_state_is_clear(app)


def test_startup_failure_propagates_without_publishing_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed container build must not publish incomplete dependencies."""

    build = MagicMock(
        side_effect=RuntimeError("Container initialization failed")
    )

    monkeypatch.setattr(app_module, "build_container", build)

    app = app_module.create_app(make_settings())

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            pytest.fail("Lifespan must not start after a build failure.")

    with pytest.raises(
        RuntimeError,
        match="Container initialization failed",
    ):
        asyncio.run(exercise_lifespan())

    build.assert_called_once()
    assert_application_state_is_clear(app)


def test_each_application_instance_owns_an_independent_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Separate application instances must not share lifecycle state."""

    first_container = make_container(retrieval_top_k=5)
    second_container = make_container(retrieval_top_k=11)

    build = MagicMock(
        side_effect=[first_container, second_container]
    )

    monkeypatch.setattr(app_module, "build_container", build)

    settings = make_settings()

    first_app = app_module.create_app(settings)
    second_app = app_module.create_app(settings)

    async def exercise_lifespans() -> None:
        async with (
            first_app.router.lifespan_context(first_app),
            second_app.router.lifespan_context(second_app),
        ):
            assert first_app.state.container is first_container
            assert second_app.state.container is second_container

            assert first_app.state.container is not (
                second_app.state.container
            )

            assert first_app.state.retrieval_top_k == 5
            assert second_app.state.retrieval_top_k == 11

    asyncio.run(exercise_lifespans())

    build.assert_called_with(settings)
    assert build.call_count == 2

    first_container.close.assert_called_once_with()
    second_container.close.assert_called_once_with()

    assert_application_state_is_clear(first_app)
    assert_application_state_is_clear(second_app)
