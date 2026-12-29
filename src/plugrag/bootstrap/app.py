"""
FastAPI application factory for PlugRAG.

The bootstrap layer owns application composition and resource lifecycle.

Infrastructure construction is deferred until application startup.
Importing this module must not eagerly load embedding models, tokenizer
libraries, OpenTelemetry SDK packages, or other heavyweight dependencies.

Application readiness is published only after successful model manifest
resolution, telemetry initialization, container construction, and
dependency publication. Readiness is revoked before shutdown begins.

The application lifespan owns the telemetry manager lifecycle.
The application container retains ownership of its infrastructure
resources and does not shut down the telemetry manager.

Logging configuration is established at application creation using
validated application settings.

Ordinary API request bodies and document-upload request bodies are
bounded at the ASGI boundary before reaching FastAPI. Upload requests
use a separate limit so larger multipart requests do not weaken the
ordinary API request-body limit.

Request correlation remains outermost so rejected requests receive
the same correlation response header as accepted requests.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI

from plugrag.api.middleware import (
    RequestBodyLimitMiddleware,
    RequestCorrelationMiddleware,
    UploadRequestBodyLimitMiddleware,
)
from plugrag.api.router import router as api_router
from plugrag.config.settings import Settings
from plugrag.infrastructure.model_provisioning.manifest import (
    resolve_runtime_settings,
)
from plugrag.observability.logging_config import configure_logging
from plugrag.observability.noop_telemetry import NoOpTelemetry

if TYPE_CHECKING:
    from plugrag.bootstrap.container import PlugRAGContainer
    from plugrag.observability.opentelemetry.manager import (
        OpenTelemetryManager,
    )
    from plugrag.observability.telemetry import Telemetry


logger = logging.getLogger("plugrag.bootstrap.app")


def build_container(
    settings: Settings,
    *,
    telemetry: Telemetry | None = None,
) -> PlugRAGContainer:
    """
    Lazily construct the production application container.

    The type-only import provides precise return typing without importing
    infrastructure adapters when this module is loaded.

    The optional telemetry argument is passed to the application service
    composition root. The container does not own telemetry lifecycle.

    Omitting telemetry preserves compatibility with callers that rely
    on the container factory's default telemetry behavior.

    This function is also a narrow substitution point for isolated
    application-factory tests.
    """

    from plugrag.bootstrap.container import build_container as container_factory

    if telemetry is None:
        return container_factory(settings)

    return container_factory(settings, telemetry=telemetry)


def _log_cleanup_failure(message: str) -> None:
    """
    Report a cleanup failure without compromising subsequent cleanup.

    Logging is an auxiliary operation: a broken handler must not prevent
    the application from attempting to release its remaining resources.

    All logging failures are isolated here, including process-control
    exceptions. The cleanup operation that triggered this log remains
    the authoritative failure.
    """

    try:
        logger.exception(message)
    except BaseException:  # noqa: BLE001, S110 - logging must not interrupt cleanup
        pass


def _cleanup_lifecycle_resources(
    container: PlugRAGContainer | None,
    telemetry_manager: OpenTelemetryManager | None,
) -> BaseException | None:
    """
    Attempt cleanup of every acquired application-owned resource.

    Container and telemetry cleanup are independent operations. Failure
    to release one resource must not prevent the other cleanup operation.

    The first cleanup failure is returned so normal shutdown can report
    it after all cleanup attempts have completed. This includes process-
    control exceptions such as KeyboardInterrupt and SystemExit.

    Callers handling an existing startup or runtime exception must retain
    that original exception instead of replacing it with a cleanup error.
    They therefore deliberately ignore the returned cleanup failure
    before re-raising the original application exception.
    """

    first_error: BaseException | None = None

    if container is not None:
        try:
            container.close()
        except BaseException as exc:  # noqa: BLE001 - all independent cleanup must be attempted
            _log_cleanup_failure(
                "Failed to close the application container."
            )

            if first_error is None:
                first_error = exc

    if telemetry_manager is not None:
        try:
            telemetry_manager.shutdown()
        except BaseException as exc:  # noqa: BLE001 - all independent cleanup must be attempted
            _log_cleanup_failure(
                "Failed to shut down the telemetry manager."
            )

            if first_error is None:
                first_error = exc

    return first_error


def _clear_application_state(app: FastAPI) -> None:
    """
    Remove references published by the application lifespan.

    This operation is deliberately idempotent so it remains safe after
    partial startup, failed shutdown, or repeated cleanup attempts.
    """

    for attribute_name in (
        "container",
        "rag_orchestration_service",
        "retrieval_top_k",
        "telemetry",
    ):
        if hasattr(app.state, attribute_name):
            delattr(app.state, attribute_name)


def create_app(settings: Settings | None = None) -> FastAPI:
    """
    Create a configured FastAPI application.

    Settings are resolved once per application instance. Logging is
    configured from those resolved settings before the application
    instance is returned.

    The dedicated PlugRAG logger is configured without modifying the
    process-wide root logger.

    Observability remains optional. When enabled, an application-scoped
    OpenTelemetry manager is initialized during startup. Otherwise,
    the application injects a dependency-free NoOpTelemetry instance.

    Ordinary API requests are bounded by RequestBodyLimitMiddleware.
    Document-upload requests are bounded separately by
    UploadRequestBodyLimitMiddleware using the configured upload limit.

    RequestCorrelationMiddleware remains outermost in the middleware
    stack so every HTTP response carries its effective request ID,
    including requests rejected by either body-size guard.
    """

    resolved_settings = settings if settings is not None else Settings.from_env()

    # Configure the dedicated application logger using the validated
    # log level. The configuration function is idempotent.
    configure_logging(resolved_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """
        Construct, publish, and release application-scoped resources.

        Startup ordering is intentional:

        1. Establish a fail-closed readiness state.
        2. Resolve and validate the immutable model manifest.
        3. Initialize optional telemetry.
        4. Construct the application container with resolved settings.
        5. Publish all application dependencies.
        6. Mark the application ready.

        If startup or runtime execution fails, previously acquired
        application-owned resources are released before the original
        exception is propagated.

        During normal shutdown, readiness is revoked before cleanup.
        Both container and telemetry cleanup are attempted independently.
        """

        # Establish the fail-closed state before doing startup work.
        app.state.is_ready = False

        container: PlugRAGContainer | None = None
        telemetry_manager: OpenTelemetryManager | None = None
        telemetry: Telemetry = NoOpTelemetry()

        try:
            # Resolve the authoritative model manifest before acquiring
            # application resources or importing model adapter libraries.
            # Missing, malformed, or mismatched manifests fail startup closed.
            runtime_settings = resolve_runtime_settings(resolved_settings)

            if runtime_settings.observability_enabled:
                # Import the manager only when observability is enabled.
                # Its OpenTelemetry SDK and exporter dependencies are
                # themselves loaded lazily by manager.initialize().
                from plugrag.observability.opentelemetry.manager import (
                    OpenTelemetryManager,
                )

                telemetry_manager = OpenTelemetryManager(
                    service_name=runtime_settings.app_name,
                    otlp_endpoint=(
                        runtime_settings.otel_exporter_otlp_endpoint
                    ),
                )

                telemetry_manager.initialize()
                telemetry = telemetry_manager

            # The container receives the selected telemetry implementation.
            # Its own lifecycle remains limited to infrastructure resources.
            container = build_container(
                runtime_settings,
                telemetry=telemetry,
            )

            # Publish the complete application dependency set first.
            app.state.container = container
            app.state.rag_orchestration_service = (
                container.rag_orchestration_service
            )
            app.state.retrieval_top_k = container.retrieval_top_k
            app.state.telemetry = telemetry

            # Readiness is the final publication step. It must never
            # precede successful resource construction and publication.
            app.state.is_ready = True

            yield

        except BaseException:
            # This path handles startup failures and exceptions raised
            # while the application is running inside its lifespan.
            app.state.is_ready = False

            # Cleanup failures, including process-control exceptions,
            # must not replace the original application exception.
            _cleanup_lifecycle_resources(
                container,
                telemetry_manager,
            )

            _clear_application_state(app)

            raise

        else:
            # Revoke readiness before releasing any application resource.
            app.state.is_ready = False

            cleanup_error = _cleanup_lifecycle_resources(
                container,
                telemetry_manager,
            )

            # Remove lifecycle-owned references even if cleanup failed.
            _clear_application_state(app)

            # On normal shutdown, report the first cleanup failure only
            # after attempting to release every acquired resource.
            if cleanup_error is not None:
                raise cleanup_error

    app = FastAPI(
        title=resolved_settings.app_name,
        lifespan=lifespan,
    )

    app.include_router(api_router)

    # Starlette places the most recently added middleware outermost.
    #
    # Registration order, from inner to outer:
    # 1. Ordinary request-body limit.
    # 2. Upload-specific request-body limit.
    # 3. Request correlation.
    #
    # The ordinary limiter bypasses the dedicated upload route. The
    # upload limiter applies its configured total-body limit to that route.
    # Correlation wraps both guards so rejected requests still receive
    # their effective X-Request-ID response header.
    app.add_middleware(RequestBodyLimitMiddleware)
    app.add_middleware(
        UploadRequestBodyLimitMiddleware,
        max_upload_request_bytes=(
            resolved_settings.max_upload_request_bytes
        ),
    )
    app.add_middleware(RequestCorrelationMiddleware)

    return app


__all__ = ["build_container", "create_app"]
