"""Regression tests for OpenTelemetry OTLP endpoint validation."""

from __future__ import annotations

import pytest

from plugrag.observability.opentelemetry.manager import (
    _build_signal_endpoint,
)


class TestOTLPEndpointValidation:
    """Verify malformed and unsafe OTLP endpoint URLs are rejected."""

    @pytest.mark.parametrize(
        "endpoint",
        [
            "http://localhost:invalid",
            "http://localhost:99999",
            "http://localhost:",
            "http://local host:4318",
            "http://localhost:4318/path with spaces",
            "http://localhost:4318/\nmalicious",
            "http://localhost:4318/\tmalicious",
            "\nhttp://localhost:4318",
            "\thttp://localhost:4318",
        ],
    )
    def test_rejects_malformed_or_whitespace_endpoint(
        self,
        endpoint: str,
    ) -> None:
        with pytest.raises(ValueError):
            _build_signal_endpoint(endpoint, "traces")

    @pytest.mark.parametrize(
        ("endpoint", "signal", "expected"),
        [
            (
                "http://localhost:4318",
                "traces",
                "http://localhost:4318/v1/traces",
            ),
            (
                "https://collector.example.com",
                "metrics",
                "https://collector.example.com/v1/metrics",
            ),
            (
                "http://localhost:4318/otel/",
                "traces",
                "http://localhost:4318/otel/v1/traces",
            ),
        ],
    )
    def test_preserves_valid_endpoint_configuration(
        self,
        endpoint: str,
        signal: str,
        expected: str,
    ) -> None:
        assert _build_signal_endpoint(endpoint, signal) == expected
