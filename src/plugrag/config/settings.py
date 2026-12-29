"""
Application configuration for PlugRAG.

This module owns environment-driven application settings.

Architectural boundaries:
    - Uses only Python standard-library modules.
    - Does not import infrastructure adapters or application services.
    - Does not initialize external resources.
    - Produces an immutable, validated Settings instance.
    - Keeps provider selection explicit so unsupported configurations
      fail early rather than silently selecting another implementation.

Environment variables are read through Settings.from_env().

Model loading policy:
    Embedding models and tokenizers require local files by default.
    Normal application startup must not unexpectedly download models.

    Models must be provisioned into the Hugging Face cache before startup.
    Set EMBEDDING_LOCAL_FILES_ONLY=false or
    TOKENIZER_LOCAL_FILES_ONLY=false explicitly only in environments
    where remote model resolution is deliberately permitted.

    EMBEDDING_REVISION and TOKENIZER_REVISION optionally pin model
    resolution to specific Hugging Face revisions. Production deployments
    should use immutable commit hashes rather than mutable branches or tags.

Observability policy:
    Telemetry is disabled by default.
    When enabled, PlugRAG exports telemetry through an OpenTelemetry
    Protocol (OTLP) HTTP endpoint.

    The settings module validates endpoint configuration only. It never
    initializes exporters, network clients, telemetry providers, or other
    external resources.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

_SUPPORTED_ENVIRONMENTS = frozenset(
    {"development", "test", "staging", "production"}
)

_SUPPORTED_LOG_LEVELS = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)

_SUPPORTED_LLM_PROVIDERS = frozenset({"ollama"})
_SUPPORTED_EMBEDDING_PROVIDERS = frozenset({"huggingface"})
_SUPPORTED_VECTOR_STORE_PROVIDERS = frozenset({"qdrant"})

_DEFAULT_OTLP_ENDPOINT = "http://localhost:4318"


def _parse_bool(name: str, value: str) -> bool:
    """Parse an explicitly supplied environment boolean."""

    normalized = value.strip().lower()

    if normalized in {"true", "1", "yes", "on"}:
        return True

    if normalized in {"false", "0", "no", "off"}:
        return False

    raise ValueError(
        f"{name} must be one of true/false, 1/0, yes/no, or on/off."
    )


def _parse_int(name: str, value: str) -> int:
    """Parse an integer environment setting."""

    try:
        return int(value.strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc


def _parse_float(name: str, value: str) -> float:
    """Parse a finite floating-point environment setting."""

    try:
        parsed = float(value.strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number.") from exc

    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite.")

    return parsed


def _validate_otlp_endpoint(value: str) -> None:
    """
    Validate an absolute HTTP(S) OTLP collector endpoint.

    Paths are permitted because collectors may expose OTLP endpoints
    behind a reverse proxy or under a deployment-specific base path.

    Credentials, query parameters, and fragments are deliberately
    rejected to prevent accidental inclusion of secrets in endpoint
    configuration and telemetry diagnostics.

    An explicitly supplied port must be within the valid TCP port range.
    """

    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        port = parsed.port

    except ValueError as exc:
        raise ValueError(
            "otel_exporter_otlp_endpoint must be a valid HTTP(S) URL."
        ) from exc

    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError(
            "otel_exporter_otlp_endpoint must use HTTP or HTTPS."
        )

    if not parsed.netloc or not hostname:
        raise ValueError(
            "otel_exporter_otlp_endpoint must include a hostname."
        )

    if port is not None and not 1 <= port <= 65535:
        raise ValueError(
            "otel_exporter_otlp_endpoint must use a port between "
            "1 and 65535."
        )

    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            "otel_exporter_otlp_endpoint must not contain credentials."
        )

    if parsed.query or parsed.fragment:
        raise ValueError(
            "otel_exporter_otlp_endpoint must not contain a query "
            "string or fragment."
        )


@dataclass(frozen=True, slots=True)
class Settings:
    """
    Immutable runtime configuration for the PlugRAG application.

    Values correspond to environment variables documented in
    the project's .env.example file, with additional settings required
    by the API composition root.

    The settings object contains configuration only. It does not
    construct tokenizers, embedding models, database clients, providers,
    or telemetry exporters.
    """

    # ------------------------------------------------------------------
    # Application
    # ------------------------------------------------------------------

    app_env: str = "development"
    app_name: str = "PlugRAG"
    log_level: str = "INFO"

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    observability_enabled: bool = False
    otel_exporter_otlp_endpoint: str = _DEFAULT_OTLP_ENDPOINT

    # ------------------------------------------------------------------
    # Generation provider
    # ------------------------------------------------------------------

    llm_provider: str = "ollama"
    llm_model: str = "qwen2.5:0.5b"
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout_seconds: float = 120.0

    # ------------------------------------------------------------------
    # Embedding provider
    # ------------------------------------------------------------------

    embedding_provider: str = "huggingface"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_revision: str | None = None
    embedding_local_files_only: bool = True
    embedding_dimensions: int = 384
    embedding_device: str | None = None

    # ------------------------------------------------------------------
    # Vector storage
    # ------------------------------------------------------------------

    vector_store_provider: str = "qdrant"
    qdrant_persist_directory: Path = Path("./data/qdrant")
    qdrant_collection_name: str = "plugrag_chunks"

    # ------------------------------------------------------------------
    # Document storage and uploads
    # ------------------------------------------------------------------

    document_storage_directory: Path = Path("./data/documents")
    max_upload_request_bytes: int = 104857600
    max_upload_file_bytes: int = 52428800
    max_upload_files: int = 10

    # ------------------------------------------------------------------
    # Document chunking
    # ------------------------------------------------------------------

    chunk_size: int = 500
    chunk_overlap: int = 100

    # ------------------------------------------------------------------
    # Retrieval and context assembly
    # ------------------------------------------------------------------

    retrieval_top_k: int = 5
    context_max_tokens: int = 4096

    # ------------------------------------------------------------------
    # Token counting
    # ------------------------------------------------------------------

    tokenizer_model: str = "Qwen/Qwen2.5-0.5B"
    tokenizer_revision: str | None = None
    tokenizer_local_files_only: bool = True

    def __post_init__(self) -> None:
        """Validate and normalize all configuration values."""

        self._validate_non_empty_string("app_env", self.app_env)
        self._validate_non_empty_string("app_name", self.app_name)
        self._validate_non_empty_string("log_level", self.log_level)

        if self.app_env not in _SUPPORTED_ENVIRONMENTS:
            raise ValueError(
                "app_env must be one of: "
                + ", ".join(sorted(_SUPPORTED_ENVIRONMENTS))
            )

        normalized_log_level = self.log_level.upper()

        if normalized_log_level not in _SUPPORTED_LOG_LEVELS:
            raise ValueError(
                "log_level must be one of: "
                + ", ".join(sorted(_SUPPORTED_LOG_LEVELS))
            )

        object.__setattr__(self, "log_level", normalized_log_level)

        self._normalize_provider(
            "llm_provider",
            self.llm_provider,
            _SUPPORTED_LLM_PROVIDERS,
        )
        self._normalize_provider(
            "embedding_provider",
            self.embedding_provider,
            _SUPPORTED_EMBEDDING_PROVIDERS,
        )
        self._normalize_provider(
            "vector_store_provider",
            self.vector_store_provider,
            _SUPPORTED_VECTOR_STORE_PROVIDERS,
        )

        if not isinstance(self.observability_enabled, bool):
            raise TypeError(
                "observability_enabled must be a boolean."
            )

        self._validate_non_empty_string(
            "otel_exporter_otlp_endpoint",
            self.otel_exporter_otlp_endpoint,
        )
        _validate_otlp_endpoint(self.otel_exporter_otlp_endpoint)

        self._validate_non_empty_string("llm_model", self.llm_model)
        self._validate_non_empty_string(
            "ollama_base_url",
            self.ollama_base_url,
        )
        self._validate_positive_number(
            "ollama_timeout_seconds",
            self.ollama_timeout_seconds,
        )

        self._validate_non_empty_string(
            "embedding_model",
            self.embedding_model,
        )

        if self.embedding_revision is not None:
            self._validate_non_empty_string(
                "embedding_revision",
                self.embedding_revision,
            )

        if not isinstance(self.embedding_local_files_only, bool):
            raise TypeError(
                "embedding_local_files_only must be a boolean."
            )

        self._validate_positive_integer(
            "embedding_dimensions",
            self.embedding_dimensions,
        )

        if self.embedding_device is not None:
            if not isinstance(self.embedding_device, str):
                raise TypeError("embedding_device must be a string or None.")

            normalized_device = self.embedding_device.strip()

            object.__setattr__(
                self,
                "embedding_device",
                normalized_device or None,
            )

        if not isinstance(self.qdrant_persist_directory, Path):
            raise TypeError("qdrant_persist_directory must be a Path.")

        if not str(self.qdrant_persist_directory).strip():
            raise ValueError(
                "qdrant_persist_directory must not be empty."
            )

        object.__setattr__(
            self,
            "qdrant_persist_directory",
            self.qdrant_persist_directory.expanduser(),
        )

        if not isinstance(self.document_storage_directory, Path):
            raise TypeError("document_storage_directory must be a Path.")

        # pathlib.Path("") is normalized to Path(".") before it reaches
        # this dataclass. Reject "." as well so an empty path cannot be
        # silently accepted as the document-storage directory.
        if str(self.document_storage_directory).strip() in {"", "."}:
            raise ValueError(
                "document_storage_directory must not be empty."
            )

        object.__setattr__(
            self,
            "document_storage_directory",
            self.document_storage_directory.expanduser(),
        )

        self._validate_non_empty_string(
            "qdrant_collection_name",
            self.qdrant_collection_name,
        )

        self._validate_positive_integer(
            "max_upload_request_bytes",
            self.max_upload_request_bytes,
        )
        self._validate_positive_integer(
            "max_upload_file_bytes",
            self.max_upload_file_bytes,
        )
        self._validate_positive_integer(
            "max_upload_files",
            self.max_upload_files,
        )

        if self.max_upload_file_bytes > self.max_upload_request_bytes:
            raise ValueError(
                "max_upload_file_bytes must not exceed "
                "max_upload_request_bytes."
            )

        self._validate_positive_integer("chunk_size", self.chunk_size)

        if (
            isinstance(self.chunk_overlap, bool)
            or not isinstance(self.chunk_overlap, int)
        ):
            raise TypeError("chunk_overlap must be an integer.")

        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must not be negative.")

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size."
            )

        self._validate_positive_integer(
            "retrieval_top_k",
            self.retrieval_top_k,
        )
        self._validate_positive_integer(
            "context_max_tokens",
            self.context_max_tokens,
        )

        self._validate_non_empty_string(
            "tokenizer_model",
            self.tokenizer_model,
        )

        if self.tokenizer_revision is not None:
            self._validate_non_empty_string(
                "tokenizer_revision",
                self.tokenizer_revision,
            )

        if not isinstance(self.tokenizer_local_files_only, bool):
            raise TypeError(
                "tokenizer_local_files_only must be a boolean."
            )

    @staticmethod
    def _validate_non_empty_string(name: str, value: str) -> None:
        """Reject non-string, empty, and whitespace-only settings."""

        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string.")

        if not value or not value.strip():
            raise ValueError(f"{name} must not be empty.")

        if value != value.strip():
            raise ValueError(
                f"{name} must not contain surrounding whitespace."
            )

    @staticmethod
    def _validate_positive_integer(name: str, value: int) -> None:
        """Validate positive integer configuration values."""

        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")

        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    @staticmethod
    def _validate_positive_number(name: str, value: float) -> None:
        """Validate positive finite numeric configuration values."""

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number.")

        try:
            is_finite = math.isfinite(value)
        except OverflowError as exc:
            raise ValueError(f"{name} must be finite.") from exc

        if not is_finite:
            raise ValueError(f"{name} must be finite.")

        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    def _normalize_provider(
        self,
        name: str,
        value: str,
        supported: frozenset[str],
    ) -> None:
        """Validate and normalize a provider selection."""

        self._validate_non_empty_string(name, value)

        normalized = value.lower()

        if normalized not in supported:
            raise ValueError(
                f"Unsupported {name}: {value!r}. "
                f"Supported values: {', '.join(sorted(supported))}."
            )

        object.__setattr__(self, name, normalized)

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
    ) -> Settings:
        """
        Construct validated settings from environment variables.

        Args:
            environ:
                Optional mapping used instead of os.environ.
                Supplying a mapping makes configuration deterministic
                and straightforward to test.

        Returns:
            A validated immutable Settings instance.

        Notes:
            This method reads environment variables only. It does not
            automatically parse .env files. Deployment tooling or the
            process launcher is responsible for loading those values
            into the process environment.
        """

        source = os.environ if environ is None else environ

        def get(name: str, default: str) -> str:
            value = source.get(name, default)

            if not isinstance(value, str):
                raise TypeError(f"{name} must be supplied as a string.")

            return value

        embedding_revision_value = get("EMBEDDING_REVISION", "")
        tokenizer_revision_value = get("TOKENIZER_REVISION", "")

        return cls(
            app_env=get("APP_ENV", "development"),
            app_name=get("APP_NAME", "PlugRAG"),
            log_level=get("LOG_LEVEL", "INFO"),

            observability_enabled=_parse_bool(
                "OBSERVABILITY_ENABLED",
                get("OBSERVABILITY_ENABLED", "false"),
            ),
            otel_exporter_otlp_endpoint=get(
                "OTEL_EXPORTER_OTLP_ENDPOINT",
                _DEFAULT_OTLP_ENDPOINT,
            ),

            llm_provider=get("LLM_PROVIDER", "ollama"),
            llm_model=get("LLM_MODEL", "qwen2.5:0.5b"),
            ollama_base_url=get(
                "OLLAMA_BASE_URL",
                "http://localhost:11434",
            ),
            ollama_timeout_seconds=_parse_float(
                "OLLAMA_TIMEOUT_SECONDS",
                get("OLLAMA_TIMEOUT_SECONDS", "120"),
            ),

            embedding_provider=get(
                "EMBEDDING_PROVIDER",
                "huggingface",
            ),
            embedding_model=get(
                "EMBEDDING_MODEL",
                "BAAI/bge-small-en-v1.5",
            ),
            embedding_revision=(
                embedding_revision_value
                if embedding_revision_value
                else None
            ),
            embedding_local_files_only=_parse_bool(
                "EMBEDDING_LOCAL_FILES_ONLY",
                get("EMBEDDING_LOCAL_FILES_ONLY", "true"),
            ),
            embedding_dimensions=_parse_int(
                "EMBEDDING_DIMENSIONS",
                get("EMBEDDING_DIMENSIONS", "384"),
            ),
            embedding_device=get("EMBEDDING_DEVICE", "").strip() or None,

            vector_store_provider=get(
                "VECTOR_STORE_PROVIDER",
                "qdrant",
            ),
            qdrant_persist_directory=Path(
                get("QDRANT_PERSIST_DIRECTORY", "./data/qdrant")
            ),
            qdrant_collection_name=get(
                "QDRANT_COLLECTION_NAME",
                "plugrag_chunks",
            ),

            document_storage_directory=Path(
                get(
                    "DOCUMENT_STORAGE_DIRECTORY",
                    "./data/documents",
                )
            ),
            max_upload_request_bytes=_parse_int(
                "MAX_UPLOAD_REQUEST_BYTES",
                get("MAX_UPLOAD_REQUEST_BYTES", "104857600"),
            ),
            max_upload_file_bytes=_parse_int(
                "MAX_UPLOAD_FILE_BYTES",
                get("MAX_UPLOAD_FILE_BYTES", "52428800"),
            ),
            max_upload_files=_parse_int(
                "MAX_UPLOAD_FILES",
                get("MAX_UPLOAD_FILES", "10"),
            ),

            chunk_size=_parse_int(
                "CHUNK_SIZE",
                get("CHUNK_SIZE", "500"),
            ),
            chunk_overlap=_parse_int(
                "CHUNK_OVERLAP",
                get("CHUNK_OVERLAP", "100"),
            ),

            retrieval_top_k=_parse_int(
                "RETRIEVAL_TOP_K",
                get("RETRIEVAL_TOP_K", "5"),
            ),
            context_max_tokens=_parse_int(
                "CONTEXT_MAX_TOKENS",
                get("CONTEXT_MAX_TOKENS", "4096"),
            ),

            tokenizer_model=get(
                "TOKENIZER_MODEL",
                "Qwen/Qwen2.5-0.5B",
            ),
            tokenizer_revision=(
                tokenizer_revision_value
                if tokenizer_revision_value
                else None
            ),
            tokenizer_local_files_only=_parse_bool(
                "TOKENIZER_LOCAL_FILES_ONLY",
                get("TOKENIZER_LOCAL_FILES_ONLY", "true"),
            ),
        )


__all__ = ["Settings"]
