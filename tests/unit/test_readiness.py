"""
Tests for the PlugRAG application readiness contract.

These tests verify that readiness follows the real FastAPI application
lifespan without constructing external infrastructure.

Container construction is mocked so the tests do not require:
    - Downloaded embedding models.
    - Cached Hugging Face tokenizers.
    - A running Ollama server.
    - Qdrant initialization or persistent storage.

Model-manifest resolution is bypassed because manifest enforcement
has dedicated tests. These tests focus on readiness and lifecycle.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import plugrag.bootstrap.app as app_module
from plugrag.config.settings import Settings


@pytest.fixture(autouse=True)
def bypass_model_manifest_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep readiness tests independent of the local model cache."""

    monkeypatch.setattr(
        app_module,
        "resolve_runtime_settings",
        lambda settings: settings,
    )


def make_container() -> MagicMock:
    """Create a minimal container substitute for lifespan tests."""

    return MagicMock(
        name="PlugRAGContainerMock",
        rag_orchestration_service=MagicMock(name="rag_orchestration_service"),
        retrieval_top_k=7,
    )


def test_readiness_returns_service_unavailable_before_startup() -> None:
    """An application outside its lifespan must not report readiness."""

    app = app_module.create_app(Settings())

    response = TestClient(app).get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "service": "plugrag-api",
    }


def test_readiness_becomes_healthy_after_successful_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Readiness is published only after container dependencies exist."""

    container = make_container()

    build = MagicMock(return_value=container)
    monkeypatch.setattr(app_module, "build_container", build)

    app = app_module.create_app(Settings())
    client = TestClient(app)

    with client:
        build.assert_called_once()

        assert app.state.container is container
        assert (
            app.state.rag_orchestration_service
            is container.rag_orchestration_service
        )
        assert app.state.retrieval_top_k == 7
        assert app.state.is_ready is True

        response = client.get("/ready")

        assert response.status_code == 200
        assert response.json() == {
            "status": "ready",
            "service": "plugrag-api",
        }

        # Liveness remains independent of readiness.
        health_response = client.get("/health")

        assert health_response.status_code == 200
        assert health_response.json() == {
            "status": "healthy",
            "service": "plugrag-api",
        }

        container.close.assert_not_called()

    # Shutdown must revoke readiness before the application is reused.
    assert app.state.is_ready is False
    container.close.assert_called_once_with()

    shutdown_response = client.get("/ready")

    assert shutdown_response.status_code == 503
    assert shutdown_response.json() == {
        "status": "not_ready",
        "service": "plugrag-api",
    }

    assert not hasattr(app.state, "container")
    assert not hasattr(app.state, "rag_orchestration_service")
    assert not hasattr(app.state, "retrieval_top_k")


def test_readiness_remains_false_when_container_construction_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed startup must never advertise the application as ready."""

    build = MagicMock(
        side_effect=RuntimeError("Container initialization failed")
    )
    monkeypatch.setattr(app_module, "build_container", build)

    app = app_module.create_app(Settings())
    client = TestClient(app)

    with (
        pytest.raises(
            RuntimeError,
            match="Container initialization failed",
        ),
        client,
    ):
        pytest.fail("Lifespan must not start after a build failure.")

    build.assert_called_once()
    assert app.state.is_ready is False

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "service": "plugrag-api",
    }


def test_readiness_is_revoked_when_container_shutdown_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown failures must not leave the application marked ready."""

    container = make_container()
    container.close.side_effect = RuntimeError("Container shutdown failed")

    monkeypatch.setattr(
        app_module,
        "build_container",
        MagicMock(return_value=container),
    )

    app = app_module.create_app(Settings())
    client = TestClient(app)

    with (
        pytest.raises(
            RuntimeError,
            match="Container shutdown failed",
        ),
        client,
    ):
        assert app.state.is_ready is True
        assert client.get("/ready").status_code == 200

    assert app.state.is_ready is False
    assert not hasattr(app.state, "container")
    assert not hasattr(app.state, "rag_orchestration_service")
    assert not hasattr(app.state, "retrieval_top_k")

    response = client.get("/ready")

    assert response.status_code == 503
