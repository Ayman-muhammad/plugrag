"""
Unit tests for PlugRAG's internal dependency diagnostics.

These tests verify:
    - Healthy, degraded, and unavailable dependency states.
    - Aggregate health-status precedence.
    - Independent handling of recognized operational failures.
    - Propagation of unexpected programming errors.
    - Runtime validation of adapter health-check contracts.
    - Protection against leaking sensitive exception messages.
    - Immutability of diagnostic result objects.

No real infrastructure, network connections, models, or persistent
storage are required.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock

import pytest

from plugrag.bootstrap.dependency_diagnostics import (
    DependencyDiagnostics,
    DependencyDiagnosticsResult,
    DependencyHealth,
    DependencyStatus,
)
from plugrag.domain.exceptions import PlugRAGOperationalError

# ---------------------------------------------------------------------------
# Test fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def generation_provider() -> MagicMock:
    """Provide an isolated mock of the Ollama generation provider."""

    provider = MagicMock()
    provider.health_check.return_value = True

    return provider


@pytest.fixture
def vector_store() -> MagicMock:
    """Provide an isolated mock of the Qdrant vector store."""

    store = MagicMock()
    store.health_check.return_value = None

    return store


@pytest.fixture
def diagnostics(
    generation_provider: MagicMock,
    vector_store: MagicMock,
) -> DependencyDiagnostics:
    """Construct the diagnostics coordinator with mocked adapters."""

    return DependencyDiagnostics(
        generation_provider=generation_provider,
        vector_store=vector_store,
    )


# ---------------------------------------------------------------------------
# Successful dependency checks
# ---------------------------------------------------------------------------


def test_both_dependencies_healthy(
    diagnostics: DependencyDiagnostics,
    generation_provider: MagicMock,
    vector_store: MagicMock,
) -> None:
    """Both healthy dependencies produce an overall healthy result."""

    result = diagnostics.check()

    assert isinstance(result, DependencyDiagnosticsResult)
    assert result.status is DependencyStatus.HEALTHY

    assert result.ollama == DependencyHealth(
        dependency="ollama",
        status=DependencyStatus.HEALTHY,
        code="available",
    )

    assert result.qdrant == DependencyHealth(
        dependency="qdrant",
        status=DependencyStatus.HEALTHY,
        code="available",
    )

    generation_provider.health_check.assert_called_once_with()
    vector_store.health_check.assert_called_once_with()


# ---------------------------------------------------------------------------
# Degraded dependency checks
# ---------------------------------------------------------------------------


def test_missing_ollama_model_produces_degraded_status(
    diagnostics: DependencyDiagnostics,
    generation_provider: MagicMock,
    vector_store: MagicMock,
) -> None:
    """
    A reachable Ollama server without the configured model is degraded.

    Qdrant must still be checked successfully.
    """

    generation_provider.health_check.return_value = False

    result = diagnostics.check()

    assert result.status is DependencyStatus.DEGRADED

    assert result.ollama == DependencyHealth(
        dependency="ollama",
        status=DependencyStatus.DEGRADED,
        code="configured_model_missing",
    )

    assert result.qdrant.status is DependencyStatus.HEALTHY

    vector_store.health_check.assert_called_once_with()


# ---------------------------------------------------------------------------
# Recognized operational failures
# ---------------------------------------------------------------------------


def test_ollama_operational_failure_does_not_skip_qdrant_check(
    diagnostics: DependencyDiagnostics,
    generation_provider: MagicMock,
    vector_store: MagicMock,
) -> None:
    """
    An Ollama operational failure must not prevent the Qdrant check.

    The exception message must not be exposed in the diagnostic result.
    """

    generation_provider.health_check.side_effect = (
        PlugRAGOperationalError(
            "Internal Ollama endpoint and credential information."
        )
    )

    result = diagnostics.check()

    assert result.status is DependencyStatus.UNAVAILABLE

    assert result.ollama == DependencyHealth(
        dependency="ollama",
        status=DependencyStatus.UNAVAILABLE,
        code="provider_unavailable",
    )

    assert result.qdrant.status is DependencyStatus.HEALTHY

    vector_store.health_check.assert_called_once_with()

    assert "credential" not in repr(result).lower()
    assert "endpoint" not in repr(result).lower()


def test_qdrant_operational_failure_produces_unavailable_status(
    diagnostics: DependencyDiagnostics,
    generation_provider: MagicMock,
    vector_store: MagicMock,
) -> None:
    """A Qdrant operational failure produces an unavailable result."""

    vector_store.health_check.side_effect = PlugRAGOperationalError(
        "Sensitive Qdrant connection details."
    )

    result = diagnostics.check()

    assert result.status is DependencyStatus.UNAVAILABLE

    assert result.ollama.status is DependencyStatus.HEALTHY

    assert result.qdrant == DependencyHealth(
        dependency="qdrant",
        status=DependencyStatus.UNAVAILABLE,
        code="vector_store_unavailable",
    )

    generation_provider.health_check.assert_called_once_with()


def test_both_operational_failures_produce_unavailable_status(
    diagnostics: DependencyDiagnostics,
    generation_provider: MagicMock,
    vector_store: MagicMock,
) -> None:
    """Failures in both dependencies produce an unavailable result."""

    generation_provider.health_check.side_effect = (
        PlugRAGOperationalError("Ollama internal failure.")
    )

    vector_store.health_check.side_effect = PlugRAGOperationalError(
        "Qdrant internal failure."
    )

    result = diagnostics.check()

    assert result.status is DependencyStatus.UNAVAILABLE

    assert result.ollama.status is DependencyStatus.UNAVAILABLE
    assert result.qdrant.status is DependencyStatus.UNAVAILABLE

    generation_provider.health_check.assert_called_once_with()
    vector_store.health_check.assert_called_once_with()


# ---------------------------------------------------------------------------
# Aggregate status precedence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ollama_status", "qdrant_status", "expected_status"),
    [
        (
            DependencyStatus.HEALTHY,
            DependencyStatus.HEALTHY,
            DependencyStatus.HEALTHY,
        ),
        (
            DependencyStatus.DEGRADED,
            DependencyStatus.HEALTHY,
            DependencyStatus.DEGRADED,
        ),
        (
            DependencyStatus.HEALTHY,
            DependencyStatus.DEGRADED,
            DependencyStatus.DEGRADED,
        ),
        (
            DependencyStatus.DEGRADED,
            DependencyStatus.DEGRADED,
            DependencyStatus.DEGRADED,
        ),
        (
            DependencyStatus.UNAVAILABLE,
            DependencyStatus.HEALTHY,
            DependencyStatus.UNAVAILABLE,
        ),
        (
            DependencyStatus.HEALTHY,
            DependencyStatus.UNAVAILABLE,
            DependencyStatus.UNAVAILABLE,
        ),
        (
            DependencyStatus.DEGRADED,
            DependencyStatus.UNAVAILABLE,
            DependencyStatus.UNAVAILABLE,
        ),
        (
            DependencyStatus.UNAVAILABLE,
            DependencyStatus.DEGRADED,
            DependencyStatus.UNAVAILABLE,
        ),
        (
            DependencyStatus.UNAVAILABLE,
            DependencyStatus.UNAVAILABLE,
            DependencyStatus.UNAVAILABLE,
        ),
    ],
)
def test_aggregate_status_precedence(
    ollama_status: DependencyStatus,
    qdrant_status: DependencyStatus,
    expected_status: DependencyStatus,
) -> None:
    """Unavailable takes precedence over degraded, then healthy."""

    ollama = DependencyHealth(
        dependency="ollama",
        status=ollama_status,
        code="test",
    )

    qdrant = DependencyHealth(
        dependency="qdrant",
        status=qdrant_status,
        code="test",
    )

    result = DependencyDiagnostics._aggregate_status(
        ollama,
        qdrant,
    )

    assert result is expected_status


# ---------------------------------------------------------------------------
# Unexpected exception handling
# ---------------------------------------------------------------------------


def test_unexpected_ollama_exception_propagates(
    diagnostics: DependencyDiagnostics,
    generation_provider: MagicMock,
    vector_store: MagicMock,
) -> None:
    """
    Unexpected Ollama exceptions must not be hidden as availability errors.

    This preserves visibility of programming defects and unexpected
    failures outside the recognized operational exception hierarchy.
    """

    generation_provider.health_check.side_effect = RuntimeError(
        "Unexpected Ollama programming failure."
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected Ollama programming failure.",
    ):
        diagnostics.check()

    # The unexpected failure propagates before the second check begins.
    vector_store.health_check.assert_not_called()


def test_unexpected_qdrant_exception_propagates(
    diagnostics: DependencyDiagnostics,
    generation_provider: MagicMock,
    vector_store: MagicMock,
) -> None:
    """Unexpected Qdrant exceptions must propagate to the caller."""

    vector_store.health_check.side_effect = RuntimeError(
        "Unexpected Qdrant programming failure."
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected Qdrant programming failure.",
    ):
        diagnostics.check()

    generation_provider.health_check.assert_called_once_with()


# ---------------------------------------------------------------------------
# Adapter contract validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_result",
    [
        None,
        0,
        1,
        "true",
        "false",
        [],
        {},
    ],
)
def test_invalid_ollama_health_check_result_raises_type_error(
    generation_provider: MagicMock,
    vector_store: MagicMock,
    invalid_result: object,
) -> None:
    """Ollama health checks must return an actual boolean."""

    generation_provider.health_check.return_value = invalid_result

    diagnostics = DependencyDiagnostics(
        generation_provider=generation_provider,
        vector_store=vector_store,
    )

    with pytest.raises(
        TypeError,
        match=r"must return a boolean",
    ):
        diagnostics.check()

    # Contract validation occurs before the Qdrant check.
    vector_store.health_check.assert_not_called()


@pytest.mark.parametrize(
    "invalid_result",
    [
        False,
        True,
        0,
        1,
        "healthy",
        [],
        {},
        object(),
    ],
)
def test_invalid_qdrant_health_check_result_raises_type_error(
    generation_provider: MagicMock,
    vector_store: MagicMock,
    invalid_result: object,
) -> None:
    """
    Qdrant health checks must return exactly None on success.

    Any other return value violates the adapter contract and must not
    be interpreted as a successful health check.
    """

    vector_store.health_check.return_value = invalid_result

    diagnostics = DependencyDiagnostics(
        generation_provider=generation_provider,
        vector_store=vector_store,
    )

    with pytest.raises(
        TypeError,
        match=r"must return None",
    ):
        diagnostics.check()

    generation_provider.health_check.assert_called_once_with()
    vector_store.health_check.assert_called_once_with()


# ---------------------------------------------------------------------------
# Result immutability
# ---------------------------------------------------------------------------


def test_dependency_health_is_immutable() -> None:
    """Individual dependency results cannot be modified after creation."""

    health = DependencyHealth(
        dependency="ollama",
        status=DependencyStatus.HEALTHY,
        code="available",
    )

    with pytest.raises(FrozenInstanceError):
        health.status = DependencyStatus.UNAVAILABLE  # type: ignore[misc]


def test_aggregate_diagnostics_result_is_immutable() -> None:
    """Aggregate diagnostic results cannot be modified after creation."""

    health = DependencyHealth(
        dependency="ollama",
        status=DependencyStatus.HEALTHY,
        code="available",
    )

    result = DependencyDiagnosticsResult(
        status=DependencyStatus.HEALTHY,
        ollama=health,
        qdrant=DependencyHealth(
            dependency="qdrant",
            status=DependencyStatus.HEALTHY,
            code="available",
        ),
    )

    with pytest.raises(FrozenInstanceError):
        result.status = DependencyStatus.UNAVAILABLE  # type: ignore[misc]
