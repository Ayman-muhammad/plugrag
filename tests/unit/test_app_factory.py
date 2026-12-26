"""
Unit tests for the PlugRAG FastAPI application factory.

These tests verify application configuration, dependency publication,
observability integration, and resource lifecycle without constructing
real infrastructure adapters or contacting external services.

Container construction and telemetry management are mocked. The tests
exercise the actual FastAPI lifespan directly, avoiding unnecessary
coupling to HTTP client compatibility.

Model-manifest resolution is bypassed here because manifest enforcement
has dedicated tests. These tests focus on application lifecycle behavior.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI

import plugrag.bootstrap.app as app_module
import plugrag.observability.opentelemetry.manager as manager_module
from plugrag.api.middleware import (
    RequestBodyLimitMiddleware,
    RequestCorrelationMiddleware,
)
from plugrag.config.settings import Settings
from plugrag.observability.noop_telemetry import NoOpTelemetry


@pytest.fixture(autouse=True)
def bypass_model_manifest_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep lifecycle tests independent of the local model cache."""

    monkeypatch.setattr(
        app_module,
        "resolve_runtime_settings",
        lambda settings: settings,
    )


def make_settings(*, observability_enabled: bool = False) -> Settings:
    """Create valid, isolated settings for application-factory tests."""
    return replace(
        Settings(),
        observability_enabled=observability_enabled,
    )


def make_container(
    *,
    retrieval_top_k: int = 7,
) -> MagicMock:
    """
    Create a lightweight container substitute.

    The application factory requires the container to expose the
    orchestration service, retrieval limit, and close operation.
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
    assert not hasattr(app.state, "telemetry")


def install_fake_telemetry_manager(
    monkeypatch: pytest.MonkeyPatch,
    *,
    events: list[str] | None = None,
    initialize_error: BaseException | None = None,
    shutdown_error: BaseException | None = None,
) -> MagicMock:
    """
    Install a controllable telemetry-manager substitute.

    The returned constructor mock exposes the created manager through
    its return value, allowing tests to verify lifecycle operations.
    """

    manager = MagicMock(name="OpenTelemetryManagerMock")
    manager.initialize.side_effect = (
        initialize_error if initialize_error is not None else None
    )
    manager.shutdown.side_effect = (
        shutdown_error if shutdown_error is not None else None
    )

    if events is not None:
        manager.initialize.side_effect = (
            lambda: events.append("telemetry_initialize")
        )
        manager.shutdown.side_effect = (
            lambda: events.append("telemetry_shutdown")
        )

        if initialize_error is not None:
            manager.initialize.side_effect = [
                initialize_error,
            ]

        if shutdown_error is not None:
            manager.shutdown.side_effect = [
                shutdown_error,
            ]

    constructor = MagicMock(
        name="OpenTelemetryManagerConstructor",
        return_value=manager,
    )

    monkeypatch.setattr(
        manager_module,
        "OpenTelemetryManager",
        constructor,
    )

    return constructor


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


def test_create_app_registers_request_boundary_middleware_in_correct_order() -> None:
    """
    Both request-boundary middleware layers must be registered.

    Correlation middleware must be outermost so that rejected requests,
    including HTTP 413 responses, receive an X-Request-ID header.
    """

    app = app_module.create_app(make_settings())

    registered_middleware = [
        middleware.cls
        for middleware in app.user_middleware
    ]

    assert RequestCorrelationMiddleware in registered_middleware
    assert RequestBodyLimitMiddleware in registered_middleware

    correlation_index = registered_middleware.index(
        RequestCorrelationMiddleware
    )
    body_limit_index = registered_middleware.index(
        RequestBodyLimitMiddleware
    )

    assert correlation_index < body_limit_index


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
            build.assert_called_once()

            assert build.call_args.args == (settings,)
            assert isinstance(
                build.call_args.kwargs["telemetry"],
                NoOpTelemetry,
            )

            assert app.state.container is container
            assert (
                app.state.rag_orchestration_service
                is container.rag_orchestration_service
            )
            assert app.state.retrieval_top_k == 9
            assert isinstance(app.state.telemetry, NoOpTelemetry)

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

    assert build.call_count == 2
    first_container.close.assert_called_once_with()
    second_container.close.assert_called_once_with()

    assert_application_state_is_clear(first_app)
    assert_application_state_is_clear(second_app)


def test_disabled_observability_uses_noop_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disabled observability must inject NoOpTelemetry without a manager."""

    settings = make_settings(observability_enabled=False)
    container = make_container()
    build = MagicMock(return_value=container)

    manager_constructor = install_fake_telemetry_manager(monkeypatch)

    monkeypatch.setattr(app_module, "build_container", build)

    app = app_module.create_app(settings)

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            manager_constructor.assert_not_called()

            telemetry = build.call_args.kwargs["telemetry"]

            assert isinstance(telemetry, NoOpTelemetry)
            assert app.state.telemetry is telemetry

    asyncio.run(exercise_lifespan())

    manager_constructor.assert_not_called()
    container.close.assert_called_once_with()
    assert_application_state_is_clear(app)


def test_enabled_observability_initializes_before_container_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Telemetry must be initialized before dependent services are built."""

    settings = make_settings(observability_enabled=True)
    container = make_container()
    events: list[str] = []

    manager_constructor = install_fake_telemetry_manager(
        monkeypatch,
        events=events,
    )

    def build_container(
        received_settings: Settings,
        *,
        telemetry: object,
    ) -> MagicMock:
        assert received_settings is settings
        assert telemetry is manager_constructor.return_value
        events.append("container_build")
        return container

    build = MagicMock(side_effect=build_container)

    monkeypatch.setattr(app_module, "build_container", build)

    app = app_module.create_app(settings)

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            assert app.state.telemetry is manager_constructor.return_value
            assert app.state.container is container

            assert events == [
                "telemetry_initialize",
                "container_build",
            ]

    asyncio.run(exercise_lifespan())

    assert manager_constructor.call_count == 1
    manager_constructor.assert_called_once_with(
        service_name=settings.app_name,
        otlp_endpoint=settings.otel_exporter_otlp_endpoint,
    )

    manager_constructor.return_value.initialize.assert_called_once_with()
    manager_constructor.return_value.shutdown.assert_called_once_with()

    container.close.assert_called_once_with()

    assert events == [
        "telemetry_initialize",
        "container_build",
        "telemetry_shutdown",
    ]

    assert_application_state_is_clear(app)


def test_telemetry_initialization_failure_prevents_container_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A telemetry startup failure must prevent application construction."""

    settings = make_settings(observability_enabled=True)
    startup_error = RuntimeError("Telemetry initialization failed")

    manager_constructor = install_fake_telemetry_manager(
        monkeypatch,
        initialize_error=startup_error,
    )

    build = MagicMock()
    monkeypatch.setattr(app_module, "build_container", build)

    app = app_module.create_app(settings)

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            pytest.fail("Lifespan must not start after telemetry failure.")

    with pytest.raises(
        RuntimeError,
        match="Telemetry initialization failed",
    ):
        asyncio.run(exercise_lifespan())

    build.assert_not_called()

    manager_constructor.return_value.initialize.assert_called_once_with()
    manager_constructor.return_value.shutdown.assert_called_once_with()

    assert_application_state_is_clear(app)


def test_container_build_failure_shuts_down_initialized_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Container startup failure must roll back initialized telemetry."""

    settings = make_settings(observability_enabled=True)
    startup_error = RuntimeError("Container initialization failed")

    manager_constructor = install_fake_telemetry_manager(monkeypatch)

    build = MagicMock(side_effect=startup_error)
    monkeypatch.setattr(app_module, "build_container", build)

    app = app_module.create_app(settings)

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            pytest.fail("Lifespan must not start after container failure.")

    with pytest.raises(
        RuntimeError,
        match="Container initialization failed",
    ):
        asyncio.run(exercise_lifespan())

    build.assert_called_once()

    manager_constructor.return_value.initialize.assert_called_once_with()
    manager_constructor.return_value.shutdown.assert_called_once_with()

    assert_application_state_is_clear(app)


def test_container_close_failure_does_not_prevent_telemetry_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Telemetry cleanup must run even if container cleanup fails."""

    settings = make_settings(observability_enabled=True)
    container = make_container()
    container.close.side_effect = RuntimeError("Container shutdown failed")

    manager_constructor = install_fake_telemetry_manager(monkeypatch)

    monkeypatch.setattr(
        app_module,
        "build_container",
        MagicMock(return_value=container),
    )

    app = app_module.create_app(settings)

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            assert app.state.container is container

    with pytest.raises(
        RuntimeError,
        match="Container shutdown failed",
    ):
        asyncio.run(exercise_lifespan())

    container.close.assert_called_once_with()
    manager_constructor.return_value.shutdown.assert_called_once_with()

    assert_application_state_is_clear(app)


def test_telemetry_shutdown_failure_still_clears_application_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Telemetry shutdown failure must not leave stale application state."""

    settings = make_settings(observability_enabled=True)
    container = make_container()
    shutdown_error = RuntimeError("Telemetry shutdown failed")

    manager_constructor = install_fake_telemetry_manager(
        monkeypatch,
        shutdown_error=shutdown_error,
    )

    monkeypatch.setattr(
        app_module,
        "build_container",
        MagicMock(return_value=container),
    )

    app = app_module.create_app(settings)

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            assert app.state.container is container

    with pytest.raises(
        RuntimeError,
        match="Telemetry shutdown failed",
    ):
        asyncio.run(exercise_lifespan())

    container.close.assert_called_once_with()
    manager_constructor.return_value.shutdown.assert_called_once_with()

    assert_application_state_is_clear(app)


def test_runtime_error_is_preserved_when_both_cleanup_actions_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A runtime failure must remain primary when both cleanup actions fail.

    Cleanup must still attempt both resources, but secondary cleanup
    failures must not replace the exception raised by application work.
    """

    settings = make_settings(observability_enabled=True)
    container = make_container()

    container.close.side_effect = RuntimeError(
        "Container cleanup failed"
    )

    manager_constructor = install_fake_telemetry_manager(
        monkeypatch,
        shutdown_error=RuntimeError("Telemetry cleanup failed"),
    )

    monkeypatch.setattr(
        app_module,
        "build_container",
        MagicMock(return_value=container),
    )

    app = app_module.create_app(settings)

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            raise ValueError("Original application failure")

    with pytest.raises(
        ValueError,
        match="Original application failure",
    ):
        asyncio.run(exercise_lifespan())

    container.close.assert_called_once_with()
    manager_constructor.return_value.shutdown.assert_called_once_with()

    assert_application_state_is_clear(app)


def test_logging_failure_does_not_interrupt_lifecycle_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A broken logging handler must not interrupt independent cleanup.

    When container cleanup fails and logging that failure also raises,
    telemetry shutdown must still execute and application state must
    still be cleared.

    The original container cleanup exception remains the primary
    shutdown error.
    """

    settings = make_settings(observability_enabled=True)
    container = make_container()

    container_cleanup_error = RuntimeError(
        "Container shutdown failed"
    )
    container.close.side_effect = container_cleanup_error

    manager_constructor = install_fake_telemetry_manager(monkeypatch)

    logging_error = OSError("Logging handler failed")
    log_exception = MagicMock(side_effect=logging_error)

    monkeypatch.setattr(
        app_module.logger,
        "exception",
        log_exception,
    )

    monkeypatch.setattr(
        app_module,
        "build_container",
        MagicMock(return_value=container),
    )

    app = app_module.create_app(settings)

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            assert app.state.container is container

    with pytest.raises(
        RuntimeError,
        match="Container shutdown failed",
    ) as captured:
        asyncio.run(exercise_lifespan())

    assert captured.value is container_cleanup_error

    container.close.assert_called_once_with()

    manager_constructor.return_value.initialize.assert_called_once_with()
    manager_constructor.return_value.shutdown.assert_called_once_with()

    log_exception.assert_called_once_with(
        "Failed to close the application container."
    )

    assert_application_state_is_clear(app)


def test_process_control_failure_does_not_prevent_remaining_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A process-control exception must not interrupt independent cleanup.

    During normal shutdown, the first process-control exception must
    propagate only after telemetry shutdown has also been attempted.
    """

    settings = make_settings(observability_enabled=True)
    container = make_container()
    cleanup_events: list[str] = []

    def interrupt_container_cleanup() -> None:
        cleanup_events.append("container_close")
        raise KeyboardInterrupt("Container interrupted")

    container.close.side_effect = interrupt_container_cleanup

    manager_constructor = install_fake_telemetry_manager(
        monkeypatch,
        events=cleanup_events,
    )

    monkeypatch.setattr(
        app_module,
        "build_container",
        MagicMock(return_value=container),
    )

    app = app_module.create_app(settings)

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            assert app.state.container is container

    with pytest.raises(
        KeyboardInterrupt,
        match="Container interrupted",
    ):
        asyncio.run(exercise_lifespan())

    container.close.assert_called_once_with()
    manager_constructor.return_value.shutdown.assert_called_once_with()

    assert cleanup_events == [
        "telemetry_initialize",
        "container_close",
        "telemetry_shutdown",
    ]

    assert_application_state_is_clear(app)


def test_cleanup_process_control_failure_preserves_application_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Cleanup process-control exceptions must not mask application failures.

    Even when container cleanup raises SystemExit, telemetry shutdown
    must still be attempted and the original runtime exception retained.
    """

    settings = make_settings(observability_enabled=True)
    container = make_container()
    cleanup_events: list[str] = []

    def exit_during_container_cleanup() -> None:
        cleanup_events.append("container_close")
        raise SystemExit("Cleanup interrupted")

    container.close.side_effect = exit_during_container_cleanup

    manager_constructor = install_fake_telemetry_manager(
        monkeypatch,
        events=cleanup_events,
    )

    monkeypatch.setattr(
        app_module,
        "build_container",
        MagicMock(return_value=container),
    )

    app = app_module.create_app(settings)

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            raise ValueError("Original application failure")

    with pytest.raises(
        ValueError,
        match="Original application failure",
    ):
        asyncio.run(exercise_lifespan())

    container.close.assert_called_once_with()
    manager_constructor.return_value.shutdown.assert_called_once_with()

    assert cleanup_events == [
        "telemetry_initialize",
        "container_close",
        "telemetry_shutdown",
    ]

    assert_application_state_is_clear(app)
