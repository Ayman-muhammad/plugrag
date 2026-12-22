"""
Internal dependency diagnostics for PlugRAG.

This module provides an explicit, read-only diagnostic operation for
the infrastructure dependencies composed by the bootstrap container.

Architectural boundaries:
    - Diagnostics belong to the bootstrap layer because they inspect
      concrete infrastructure capabilities.
    - Domain and application services remain independent of this module.
    - Infrastructure adapters retain ownership of their health checks.
    - No dependency checks execute automatically during application
      startup, liveness checks, or readiness checks.

Security:
    - Results contain stable diagnostic codes, not exception messages.
    - Internal URLs, credentials, prompts, and document contents are
      never included in diagnostic results.
    - Only recognized operational failures are converted into statuses.
      Unexpected exceptions propagate so programming defects remain visible.

Dependency contracts:
    - Ollama health_check() returns True when the configured model exists
      and False when the server is reachable but the model is absent.
    - Qdrant health_check() returns None when the configured collection
      is accessible. Operational failures raise PlugRAGOperationalError.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from plugrag.domain.exceptions import PlugRAGOperationalError


class DependencyStatus(str, Enum):
    """Stable health states shared by individual and aggregate results."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class DependencyHealth:
    """
    Describe the outcome of one dependency health check.

    Attributes:
        dependency:
            Stable dependency identifier, such as ``ollama`` or ``qdrant``.
        status:
            Health classification for this dependency.
        code:
            Stable machine-readable diagnostic code. This deliberately
            avoids exposing provider exception messages.
    """

    dependency: str
    status: DependencyStatus
    code: str


@dataclass(frozen=True, slots=True)
class DependencyDiagnosticsResult:
    """
    Immutable aggregate result for PlugRAG infrastructure dependencies.

    The aggregate status is derived from the individual dependency results.
    Unavailability takes precedence over degradation.
    """

    status: DependencyStatus
    ollama: DependencyHealth
    qdrant: DependencyHealth


class OllamaHealthChecker(Protocol):
    """Minimal capability required from the configured generation provider."""

    def health_check(self) -> bool:
        """Return whether the configured Ollama model is available."""
        ...


class QdrantHealthChecker(Protocol):
    """Minimal capability required from the configured vector store."""

    def health_check(self) -> None:
        """
        Return None when the configured collection is accessible.

        Raise PlugRAGOperationalError when the collection is unavailable.
        """
        ...


class DependencyDiagnostics:
    """
    Execute explicit, read-only checks against PlugRAG dependencies.

    The coordinator does not construct, close, or otherwise manage the
    lifecycle of either dependency. Those responsibilities remain with
    the bootstrap container.

    Only PlugRAGOperationalError is translated into an unavailable
    dependency result. Unexpected exceptions deliberately propagate.
    """

    def __init__(
        self,
        *,
        generation_provider: OllamaHealthChecker,
        vector_store: QdrantHealthChecker,
    ) -> None:
        if not callable(
            getattr(generation_provider, "health_check", None)
        ):
            raise TypeError(
                "generation_provider must expose a callable health_check()."
            )

        if not callable(getattr(vector_store, "health_check", None)):
            raise TypeError(
                "vector_store must expose a callable health_check()."
            )

        self._generation_provider = generation_provider
        self._vector_store = vector_store

    def check(self) -> DependencyDiagnosticsResult:
        """
        Check both dependencies and return their aggregate health.

        Operational failures in one dependency do not prevent checking
        the other dependency.

        Unexpected exceptions are not swallowed or converted into
        availability results.
        """

        ollama_result = self._check_ollama()
        qdrant_result = self._check_qdrant()

        aggregate_status = self._aggregate_status(
            ollama_result,
            qdrant_result,
        )

        return DependencyDiagnosticsResult(
            status=aggregate_status,
            ollama=ollama_result,
            qdrant=qdrant_result,
        )

    def _check_ollama(self) -> DependencyHealth:
        """Check Ollama reachability and configured-model availability."""

        try:
            model_available = self._generation_provider.health_check()

        except PlugRAGOperationalError:
            return DependencyHealth(
                dependency="ollama",
                status=DependencyStatus.UNAVAILABLE,
                code="provider_unavailable",
            )

        # bool is deliberately required rather than accepting arbitrary
        # truthy or falsy values from an incorrectly implemented adapter.
        if not isinstance(model_available, bool):
            raise TypeError(
                "Ollama health_check() must return a boolean."
            )

        if model_available:
            return DependencyHealth(
                dependency="ollama",
                status=DependencyStatus.HEALTHY,
                code="available",
            )

        return DependencyHealth(
            dependency="ollama",
            status=DependencyStatus.DEGRADED,
            code="configured_model_missing",
        )

    def _check_qdrant(self) -> DependencyHealth:
        """Check accessibility of the configured Qdrant collection."""

        try:
            health_result = self._vector_store.health_check()

        except PlugRAGOperationalError:
            return DependencyHealth(
                dependency="qdrant",
                status=DependencyStatus.UNAVAILABLE,
                code="vector_store_unavailable",
            )

        # Qdrant's adapter contract is intentionally exception-based:
        # successful access returns None; operational failures raise.
        # Reject every other value instead of silently reporting success.
        if health_result is not None:
            raise TypeError(
                "Qdrant health_check() must return None."
            )

        return DependencyHealth(
            dependency="qdrant",
            status=DependencyStatus.HEALTHY,
            code="available",
        )

    @staticmethod
    def _aggregate_status(
        ollama: DependencyHealth,
        qdrant: DependencyHealth,
    ) -> DependencyStatus:
        """Derive overall status using explicit severity precedence."""

        statuses = (ollama.status, qdrant.status)

        if DependencyStatus.UNAVAILABLE in statuses:
            return DependencyStatus.UNAVAILABLE

        if DependencyStatus.DEGRADED in statuses:
            return DependencyStatus.DEGRADED

        return DependencyStatus.HEALTHY


__all__ = [
    "DependencyDiagnostics",
    "DependencyDiagnosticsResult",
    "DependencyHealth",
    "DependencyStatus",
    "OllamaHealthChecker",
    "QdrantHealthChecker",
]
