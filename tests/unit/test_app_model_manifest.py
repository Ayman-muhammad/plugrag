"""Tests for model-manifest enforcement during application startup."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from unittest.mock import MagicMock

import pytest

import plugrag.bootstrap.app as app_module
from plugrag.config.settings import Settings
from plugrag.infrastructure.model_provisioning.errors import (
    ModelProvisioningError,
)


def make_container() -> MagicMock:
    """Create a lightweight container substitute."""

    return MagicMock(
        name="PlugRAGContainerMock",
        rag_orchestration_service=MagicMock(
            name="rag_orchestration_service"
        ),
        retrieval_top_k=7,
    )


def test_manifest_settings_are_resolved_before_container_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The container must receive settings resolved from the manifest."""

    configured_settings = Settings()
    runtime_settings = replace(
        configured_settings,
        embedding_revision="a" * 40,
        tokenizer_revision="b" * 40,
        embedding_local_files_only=True,
        tokenizer_local_files_only=True,
    )

    events: list[str] = []
    container = make_container()

    def resolve_manifest(settings: Settings) -> Settings:
        assert settings is configured_settings
        events.append("manifest_resolution")
        return runtime_settings

    def build(
        settings: Settings,
        *,
        telemetry: object,
    ) -> MagicMock:
        assert settings is runtime_settings
        events.append("container_construction")
        return container

    resolver = MagicMock(side_effect=resolve_manifest)
    builder = MagicMock(side_effect=build)

    monkeypatch.setattr(
        app_module,
        "resolve_runtime_settings",
        resolver,
    )
    monkeypatch.setattr(
        app_module,
        "build_container",
        builder,
    )

    app = app_module.create_app(configured_settings)

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            resolver.assert_called_once_with(configured_settings)
            builder.assert_called_once()

            assert app.state.container is container
            assert events == [
                "manifest_resolution",
                "container_construction",
            ]

    asyncio.run(exercise_lifespan())

    container.close.assert_called_once_with()


def test_manifest_resolution_failure_prevents_container_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid or missing manifests must fail startup closed."""

    settings = Settings()
    startup_error = ModelProvisioningError(
        "Model manifest validation failed."
    )

    resolver = MagicMock(side_effect=startup_error)
    builder = MagicMock()

    monkeypatch.setattr(
        app_module,
        "resolve_runtime_settings",
        resolver,
    )
    monkeypatch.setattr(
        app_module,
        "build_container",
        builder,
    )

    app = app_module.create_app(settings)

    async def exercise_lifespan() -> None:
        async with app.router.lifespan_context(app):
            pytest.fail(
                "Application startup must fail when manifest resolution fails."
            )

    with pytest.raises(
        ModelProvisioningError,
        match="Model manifest validation failed",
    ):
        asyncio.run(exercise_lifespan())

    resolver.assert_called_once_with(settings)
    builder.assert_not_called()

    assert app.state.is_ready is False
    assert not hasattr(app.state, "container")
    assert not hasattr(app.state, "rag_orchestration_service")
    assert not hasattr(app.state, "retrieval_top_k")
    assert not hasattr(app.state, "telemetry")
