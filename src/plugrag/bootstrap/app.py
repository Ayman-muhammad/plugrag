"""
FastAPI application factory for PlugRAG.

The bootstrap layer owns application composition and resource lifecycle.

Infrastructure construction is deferred until application startup.
Importing this module must not eagerly load embedding models, tokenizer
libraries, or other heavyweight infrastructure dependencies.

Application readiness is published only after successful container
construction and dependency publication. It is revoked before shutdown
begins, allowing orchestration systems to stop routing traffic before
application resources are released.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI

from plugrag.api.router import router as api_router
from plugrag.config.settings import Settings

if TYPE_CHECKING:
    from plugrag.bootstrap.container import PlugRAGContainer


def build_container(settings: Settings) -> PlugRAGContainer:
    """
    Lazily construct the production application container.

    The type-only import provides precise return typing without importing
    infrastructure adapters when this module is loaded.

    Keeping the runtime import inside this function prevents importing
    the application factory from eagerly loading infrastructure
    dependencies.

    This function is also a narrow substitution point for isolated
    application-factory tests.
    """

    from plugrag.bootstrap.container import build_container as container_factory

    return container_factory(settings)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create a configured FastAPI application."""

    resolved_settings = settings if settings is not None else Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """
        Construct, publish, and release application-scoped resources.

        Readiness remains false until the complete application container
        has been constructed and all required application dependencies
        have been published to application state.

        If container construction fails, readiness remains false and
        startup fails normally. No partially initialized application is
        advertised as ready.
        """

        # Establish the fail-closed state before doing startup work.
        app.state.is_ready = False

        container = build_container(resolved_settings)

        try:
            # Publish the complete application dependency set first.
            app.state.container = container
            app.state.rag_orchestration_service = container.rag_orchestration_service
            app.state.retrieval_top_k = container.retrieval_top_k

            # Readiness is the final publication step. It must never
            # precede successful construction and dependency publication.
            app.state.is_ready = True

            yield

        finally:
            # Revoke readiness before releasing any application resource.
            # This prevents new traffic from being routed to an application
            # that is in the process of shutting down.
            app.state.is_ready = False

            try:
                container.close()
            finally:
                # Remove lifecycle-owned references even if close() fails.
                for attribute_name in (
                    "container",
                    "rag_orchestration_service",
                    "retrieval_top_k",
                ):
                    if hasattr(app.state, attribute_name):
                        delattr(app.state, attribute_name)

    app = FastAPI(
        title=resolved_settings.app_name,
        lifespan=lifespan,
    )
    app.include_router(api_router)

    return app


__all__ = ["build_container", "create_app"]
