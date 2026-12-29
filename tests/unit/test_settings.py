"""Unit tests for PlugRAG application settings.

These tests verify configuration parsing and validation without loading
models, contacting external services, or creating infrastructure resources.
"""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from plugrag.config.settings import Settings


def test_default_settings_are_valid() -> None:
    """Default settings should provide a valid development configuration."""

    settings = Settings.from_env({})

    assert settings.app_env == "development"
    assert settings.app_name == "PlugRAG"
    assert settings.log_level == "INFO"

    assert settings.observability_enabled is False
    assert settings.otel_exporter_otlp_endpoint == "http://localhost:4318"

    assert settings.llm_provider == "ollama"
    assert settings.llm_model == "qwen2.5:0.5b"
    assert settings.ollama_base_url == "http://localhost:11434"

    assert settings.embedding_provider == "huggingface"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.embedding_dimensions == 384

    assert settings.vector_store_provider == "qdrant"
    assert settings.qdrant_collection_name == "plugrag_chunks"

    assert settings.document_storage_directory == Path("./data/documents")

    assert settings.max_upload_request_bytes == 104857600
    assert settings.max_upload_file_bytes == 52428800
    assert settings.max_upload_files == 10

    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 100
    assert settings.retrieval_top_k == 5
    assert settings.context_max_tokens == 4096

    assert settings.tokenizer_model == "Qwen/Qwen2.5-0.5B"
    assert settings.tokenizer_revision is None
    assert settings.tokenizer_local_files_only is True


def test_environment_variables_are_mapped_correctly() -> None:
    """Environment values should be converted into their declared types."""

    settings = Settings.from_env(
        {
            "APP_ENV": "production",
            "APP_NAME": "PlugRAG Production",
            "LOG_LEVEL": "WARNING",
            "OBSERVABILITY_ENABLED": "true",
            "OTEL_EXPORTER_OTLP_ENDPOINT": (
                "https://otel.example.com:4318/collector"
            ),
            "LLM_PROVIDER": "ollama",
            "LLM_MODEL": "qwen2.5:0.5b",
            "OLLAMA_BASE_URL": "http://localhost:11434",
            "OLLAMA_TIMEOUT_SECONDS": "90",
            "EMBEDDING_PROVIDER": "huggingface",
            "EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
            "EMBEDDING_DIMENSIONS": "384",
            "EMBEDDING_DEVICE": "cpu",
            "VECTOR_STORE_PROVIDER": "qdrant",
            "QDRANT_PERSIST_DIRECTORY": "./test-data/qdrant",
            "QDRANT_COLLECTION_NAME": "test_chunks",
            "DOCUMENT_STORAGE_DIRECTORY": "./test-data/documents",
            "MAX_UPLOAD_REQUEST_BYTES": "209715200",
            "MAX_UPLOAD_FILE_BYTES": "104857600",
            "MAX_UPLOAD_FILES": "20",
            "CHUNK_SIZE": "600",
            "CHUNK_OVERLAP": "120",
            "RETRIEVAL_TOP_K": "8",
            "CONTEXT_MAX_TOKENS": "2048",
            "TOKENIZER_MODEL": "Qwen/Qwen2.5-0.5B",
            "TOKENIZER_REVISION": "0123456789abcdef0123456789abcdef01234567",
            "TOKENIZER_LOCAL_FILES_ONLY": "true",
        }
    )

    assert settings.app_env == "production"
    assert settings.app_name == "PlugRAG Production"
    assert settings.log_level == "WARNING"

    assert settings.observability_enabled is True
    assert (
        settings.otel_exporter_otlp_endpoint
        == "https://otel.example.com:4318/collector"
    )

    assert settings.ollama_timeout_seconds == 90.0
    assert settings.embedding_dimensions == 384
    assert settings.embedding_device == "cpu"
    assert settings.qdrant_persist_directory == Path("./test-data/qdrant")
    assert settings.qdrant_collection_name == "test_chunks"
    assert settings.document_storage_directory == Path(
        "./test-data/documents"
    )

    assert settings.max_upload_request_bytes == 209715200
    assert settings.max_upload_file_bytes == 104857600
    assert settings.max_upload_files == 20

    assert settings.chunk_size == 600
    assert settings.chunk_overlap == 120
    assert settings.retrieval_top_k == 8
    assert settings.context_max_tokens == 2048
    assert settings.tokenizer_model == "Qwen/Qwen2.5-0.5B"
    assert (
        settings.tokenizer_revision
        == "0123456789abcdef0123456789abcdef01234567"
    )
    assert settings.tokenizer_local_files_only is True


# ---------------------------------------------------------------------------
# Document storage configuration
# ---------------------------------------------------------------------------


def test_default_document_storage_directory() -> None:
    """Document storage should have a stable default location."""

    settings = Settings.from_env({})

    assert settings.document_storage_directory == Path("./data/documents")


def test_document_storage_directory_is_mapped_from_environment() -> None:
    """The document storage environment variable should be respected."""

    directory = Path("./custom-data/uploads")

    settings = Settings.from_env(
        {"DOCUMENT_STORAGE_DIRECTORY": str(directory)}
    )

    assert settings.document_storage_directory == directory


def test_document_storage_directory_must_be_a_path_instance() -> None:
    """Direct construction must preserve the declared Path contract."""

    with pytest.raises(
        TypeError,
        match="document_storage_directory must be a Path",
    ):
        Settings(
            document_storage_directory="./data/documents"  # type: ignore[arg-type]
        )


def test_document_storage_directory_cannot_be_empty() -> None:
    """An empty Path must not be accepted as a storage location."""

    with pytest.raises(
        ValueError,
        match="document_storage_directory must not be empty",
    ):
        Settings(document_storage_directory=Path(""))


def test_document_storage_directory_expands_user_home(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Home-directory references should be expanded during validation."""

    monkeypatch.setenv("HOME", "/tmp/plugrag-test-home")

    settings = Settings(
        document_storage_directory=Path("~/plugrag-documents")
    )

    assert settings.document_storage_directory == Path(
        "~/plugrag-documents"
    ).expanduser()


def test_document_storage_directory_is_not_created_when_loading_settings(
    tmp_path: Path,
) -> None:
    """Settings loading must not create document storage directories."""

    storage_path = tmp_path / "documents"

    settings = Settings.from_env(
        {"DOCUMENT_STORAGE_DIRECTORY": str(storage_path)}
    )

    assert settings.document_storage_directory == storage_path
    assert not storage_path.exists()


def test_document_storage_directory_is_immutable() -> None:
    """The storage location must remain immutable after construction."""

    settings = Settings()

    with pytest.raises(FrozenInstanceError):
        settings.document_storage_directory = Path("./other-documents")


# ---------------------------------------------------------------------------
# Document upload configuration
# ---------------------------------------------------------------------------


def test_default_upload_limits_are_valid() -> None:
    """Upload limits should have safe, documented defaults."""

    settings = Settings.from_env({})

    assert settings.max_upload_request_bytes == 104857600
    assert settings.max_upload_file_bytes == 52428800
    assert settings.max_upload_files == 10


def test_upload_limits_are_mapped_from_environment() -> None:
    """Upload environment values should be parsed as integers."""

    settings = Settings.from_env(
        {
            "MAX_UPLOAD_REQUEST_BYTES": "209715200",
            "MAX_UPLOAD_FILE_BYTES": "104857600",
            "MAX_UPLOAD_FILES": "20",
        }
    )

    assert settings.max_upload_request_bytes == 209715200
    assert settings.max_upload_file_bytes == 104857600
    assert settings.max_upload_files == 20


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("MAX_UPLOAD_REQUEST_BYTES", "invalid"),
        ("MAX_UPLOAD_FILE_BYTES", "invalid"),
        ("MAX_UPLOAD_FILES", "invalid"),
    ],
)
def test_invalid_upload_integer_environment_values_are_rejected(
    variable: str,
    value: str,
) -> None:
    with pytest.raises(ValueError):
        Settings.from_env({variable: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_upload_request_bytes", 0),
        ("max_upload_request_bytes", -1),
        ("max_upload_file_bytes", 0),
        ("max_upload_file_bytes", -1),
        ("max_upload_files", 0),
        ("max_upload_files", -1),
    ],
)
def test_upload_limits_must_be_positive(
    field: str,
    value: int,
) -> None:
    with pytest.raises(ValueError):
        Settings(**{field: value})


@pytest.mark.parametrize(
    "field",
    [
        "max_upload_request_bytes",
        "max_upload_file_bytes",
        "max_upload_files",
    ],
)
def test_upload_limits_must_be_integers(field: str) -> None:
    with pytest.raises(TypeError):
        Settings(**{field: True})


def test_upload_file_limit_cannot_exceed_request_limit() -> None:
    with pytest.raises(
        ValueError,
        match="max_upload_file_bytes must not exceed max_upload_request_bytes",
    ):
        Settings(
            max_upload_request_bytes=1024,
            max_upload_file_bytes=2048,
        )


def test_upload_file_limit_can_equal_request_limit() -> None:
    settings = Settings(
        max_upload_request_bytes=1024,
        max_upload_file_bytes=1024,
    )

    assert settings.max_upload_request_bytes == 1024
    assert settings.max_upload_file_bytes == 1024


def test_upload_limits_are_immutable() -> None:
    settings = Settings()

    with pytest.raises(FrozenInstanceError):
        settings.max_upload_files = 20


# ---------------------------------------------------------------------------
# Observability configuration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("true", True),
        ("TRUE", True),
        ("1", True),
        ("yes", True),
        ("on", True),
        ("false", False),
        ("FALSE", False),
        ("0", False),
        ("no", False),
        ("off", False),
    ],
)
def test_observability_enabled_environment_values_are_parsed(
    value: str,
    expected: bool,
) -> None:
    """Observability must use the same explicit boolean parsing policy."""

    settings = Settings.from_env(
        {"OBSERVABILITY_ENABLED": value}
    )

    assert settings.observability_enabled is expected


def test_invalid_observability_enabled_environment_value_is_rejected() -> None:
    """Unrecognized observability flags must fail configuration loading."""

    with pytest.raises(
        ValueError,
        match="OBSERVABILITY_ENABLED must be one of",
    ):
        Settings.from_env(
            {"OBSERVABILITY_ENABLED": "sometimes"}
        )


def test_observability_enabled_direct_value_must_be_boolean() -> None:
    """Direct construction must not coerce strings into booleans."""

    with pytest.raises(
        TypeError,
        match="observability_enabled must be a boolean",
    ):
        Settings(
            observability_enabled="true"  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://localhost:4318",
        "https://localhost:4318",
        "http://127.0.0.1:4318",
        "https://otel.example.com:4318/v1/otlp",
        "http://localhost:4318/custom/collector/path",
        "http://[::1]:4318",
    ],
)
def test_valid_otlp_endpoints_are_accepted(endpoint: str) -> None:
    """Valid absolute HTTP(S) collector URLs should be accepted."""

    settings = Settings(
        otel_exporter_otlp_endpoint=endpoint
    )

    assert settings.otel_exporter_otlp_endpoint == endpoint


@pytest.mark.parametrize(
    "endpoint",
    [
        "",
        " ",
        "localhost:4318",
        "/collector",
        "ftp://localhost:4318",
        "file:///tmp/collector",
        "http://",
        "https://",
        "http:///collector",
        "http://localhost:invalid",
        "http://localhost:70000",
        "http://localhost:0",
        "http://user:password@localhost:4318",
        "http://localhost:4318?token=secret",
        "http://localhost:4318#collector",
        "http://[invalid-ipv6]:4318",
    ],
)
def test_invalid_otlp_endpoints_are_rejected(endpoint: str) -> None:
    """Malformed or unsafe collector endpoints must fail validation."""

    with pytest.raises(ValueError):
        Settings(
            otel_exporter_otlp_endpoint=endpoint
        )


def test_non_string_otlp_endpoint_is_rejected() -> None:
    """Endpoint configuration must retain its declared string type."""

    with pytest.raises(
        TypeError,
        match="otel_exporter_otlp_endpoint must be a string",
    ):
        Settings(
            otel_exporter_otlp_endpoint=4318  # type: ignore[arg-type]
        )


def test_otlp_endpoint_with_surrounding_whitespace_is_rejected() -> None:
    """Configuration must not silently normalize padded endpoint values."""

    with pytest.raises(
        ValueError,
        match="otel_exporter_otlp_endpoint must not contain surrounding whitespace",
    ):
        Settings(
            otel_exporter_otlp_endpoint=" http://localhost:4318 "
        )


def test_otlp_endpoint_environment_value_is_used_when_supplied() -> None:
    """A custom collector endpoint should override the default."""

    endpoint = "https://collector.example.com:4318"

    settings = Settings.from_env(
        {"OTEL_EXPORTER_OTLP_ENDPOINT": endpoint}
    )

    assert settings.otel_exporter_otlp_endpoint == endpoint


def test_invalid_otlp_endpoint_from_environment_is_rejected() -> None:
    """Environment configuration must pass the same URL validation."""

    with pytest.raises(ValueError):
        Settings.from_env(
            {"OTEL_EXPORTER_OTLP_ENDPOINT": "ftp://localhost:4318"}
        )


def test_otlp_endpoint_is_validated_even_when_observability_is_disabled() -> None:
    """Invalid dormant configuration must not remain silently accepted."""

    with pytest.raises(ValueError):
        Settings(
            observability_enabled=False,
            otel_exporter_otlp_endpoint="not-a-valid-endpoint",
        )


# ---------------------------------------------------------------------------
# Tokenizer configuration
# ---------------------------------------------------------------------------


def test_empty_tokenizer_revision_environment_value_means_unpinned() -> None:
    """An empty environment value should preserve the optional default."""

    settings = Settings.from_env({"TOKENIZER_REVISION": ""})

    assert settings.tokenizer_revision is None


@pytest.mark.parametrize(
    "revision",
    [
        "main",
        "v1.0.0",
        "0123456789abcdef0123456789abcdef01234567",
    ],
)
def test_tokenizer_revision_accepts_non_empty_identifiers(
    revision: str,
) -> None:
    """Revision values are identifiers and are not restricted to hashes."""

    settings = Settings(tokenizer_revision=revision)

    assert settings.tokenizer_revision == revision


@pytest.mark.parametrize("revision", ["", " ", "  main", "main  "])
def test_invalid_direct_tokenizer_revision_is_rejected(
    revision: str,
) -> None:
    """Direct construction must reject empty or padded revisions."""

    with pytest.raises(ValueError):
        Settings(tokenizer_revision=revision)


def test_non_string_tokenizer_revision_is_rejected() -> None:
    """Revision configuration must not silently coerce non-string values."""

    with pytest.raises(
        TypeError,
        match="tokenizer_revision must be a string",
    ):
        Settings(tokenizer_revision=123)  # type: ignore[arg-type]


def test_non_string_tokenizer_revision_environment_value_is_rejected() -> None:
    """Environment mappings must contain string revision values."""

    with pytest.raises(
        TypeError,
        match="TOKENIZER_REVISION must be supplied as a string",
    ):
        Settings.from_env(
            {"TOKENIZER_REVISION": 123}  # type: ignore[dict-item]
        )


def test_whitespace_tokenizer_revision_environment_value_is_rejected() -> None:
    """Whitespace must not be mistaken for an unset revision."""

    with pytest.raises(
        ValueError,
        match="tokenizer_revision must not be empty",
    ):
        Settings.from_env({"TOKENIZER_REVISION": "   "})


# ---------------------------------------------------------------------------
# General environment parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("true", True),
        ("TRUE", True),
        ("1", True),
        ("yes", True),
        ("on", True),
        ("false", False),
        ("FALSE", False),
        ("0", False),
        ("no", False),
        ("off", False),
    ],
)
def test_boolean_environment_values_are_parsed(
    value: str,
    expected: bool,
) -> None:
    settings = Settings.from_env(
        {"TOKENIZER_LOCAL_FILES_ONLY": value}
    )

    assert settings.tokenizer_local_files_only is expected


def test_invalid_boolean_environment_value_is_rejected() -> None:
    with pytest.raises(ValueError):
        Settings.from_env({"TOKENIZER_LOCAL_FILES_ONLY": "sometimes"})


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("EMBEDDING_DIMENSIONS", "not-an-integer"),
        ("CHUNK_SIZE", "five-hundred"),
        ("RETRIEVAL_TOP_K", "many"),
        ("CONTEXT_MAX_TOKENS", "unlimited"),
    ],
)
def test_invalid_integer_environment_values_are_rejected(
    variable: str,
    value: str,
) -> None:
    with pytest.raises(ValueError):
        Settings.from_env({variable: value})


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "invalid"])
def test_invalid_timeout_values_are_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        Settings.from_env({"OLLAMA_TIMEOUT_SECONDS": value})


# ---------------------------------------------------------------------------
# Provider configuration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("app_env", "unknown"),
        ("log_level", "TRACE"),
        ("llm_provider", "unknown"),
        ("embedding_provider", "unknown"),
        ("vector_store_provider", "unknown"),
    ],
)
def test_unsupported_configuration_choices_are_rejected(
    field: str,
    value: str,
) -> None:
    with pytest.raises(ValueError):
        Settings(**{field: value})


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("llm_provider", "OLLAMA", "ollama"),
        ("llm_provider", "OlLaMa", "ollama"),
        ("embedding_provider", "HUGGINGFACE", "huggingface"),
        ("embedding_provider", "HuggingFace", "huggingface"),
        ("vector_store_provider", "QDRANT", "qdrant"),
        ("vector_store_provider", "Qdrant", "qdrant"),
    ],
)
def test_direct_provider_values_are_normalized(
    field: str,
    value: str,
    expected: str,
) -> None:
    """Direct Settings construction must normalize provider names."""

    settings = Settings(**{field: value})

    assert getattr(settings, field) == expected


def test_provider_names_from_environment_are_normalized() -> None:
    settings = Settings.from_env(
        {
            "LLM_PROVIDER": "OLLAMA",
            "EMBEDDING_PROVIDER": "HUGGINGFACE",
            "VECTOR_STORE_PROVIDER": "QDRANT",
        }
    )

    assert settings.llm_provider == "ollama"
    assert settings.embedding_provider == "huggingface"
    assert settings.vector_store_provider == "qdrant"


# ---------------------------------------------------------------------------
# Chunking and retrieval configuration
# ---------------------------------------------------------------------------


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError):
        Settings(chunk_size=500, chunk_overlap=500)


def test_chunk_overlap_cannot_exceed_chunk_size() -> None:
    with pytest.raises(ValueError):
        Settings(chunk_size=500, chunk_overlap=501)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("embedding_dimensions", 0),
        ("chunk_size", 0),
        ("retrieval_top_k", 0),
        ("context_max_tokens", 0),
        ("ollama_timeout_seconds", 0),
    ],
)
def test_positive_configuration_values_are_enforced(
    field: str,
    value: float,
) -> None:
    with pytest.raises(ValueError):
        Settings(**{field: value})


# ---------------------------------------------------------------------------
# Numeric validation
# ---------------------------------------------------------------------------


def test_boolean_timeout_is_rejected() -> None:
    """Booleans must not be accepted as numeric timeout values."""

    with pytest.raises(
        TypeError,
        match="ollama_timeout_seconds must be a number",
    ):
        Settings(ollama_timeout_seconds=True)  # type: ignore[arg-type]


def test_string_timeout_is_rejected() -> None:
    """Direct construction must not silently parse string values."""

    with pytest.raises(
        TypeError,
        match="ollama_timeout_seconds must be a number",
    ):
        Settings(ollama_timeout_seconds="120")  # type: ignore[arg-type]


def test_extremely_large_integer_timeout_is_rejected() -> None:
    """Integer-to-float overflow must become a configuration error."""

    with pytest.raises(
        ValueError,
        match="ollama_timeout_seconds must be finite",
    ):
        Settings(ollama_timeout_seconds=10**1000)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_direct_timeout_values_are_rejected(
    value: float,
) -> None:
    with pytest.raises(
        ValueError,
        match="ollama_timeout_seconds must be finite",
    ):
        Settings(ollama_timeout_seconds=value)


# ---------------------------------------------------------------------------
# Type validation
# ---------------------------------------------------------------------------


def test_non_string_environment_value_is_rejected() -> None:
    """Environment mappings must contain string values."""

    with pytest.raises(
        TypeError,
        match="APP_NAME must be supplied as a string",
    ):
        Settings.from_env({"APP_NAME": 123})  # type: ignore[dict-item]


def test_storage_path_must_be_a_path_instance() -> None:
    """Direct construction must preserve the declared Path contract."""

    with pytest.raises(
        TypeError,
        match="qdrant_persist_directory must be a Path",
    ):
        Settings(
            qdrant_persist_directory="./data/qdrant"  # type: ignore[arg-type]
        )


def test_tokenizer_local_files_only_must_be_boolean() -> None:
    """Direct construction must not coerce strings into booleans."""

    with pytest.raises(
        TypeError,
        match="tokenizer_local_files_only must be a boolean",
    ):
        Settings(tokenizer_local_files_only="true")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Immutability and side-effect guarantees
# ---------------------------------------------------------------------------


def test_settings_are_immutable() -> None:
    settings = Settings()

    with pytest.raises(FrozenInstanceError):
        settings.app_name = "Changed"


def test_normalized_provider_values_remain_immutable() -> None:
    settings = Settings(llm_provider="OLLAMA")

    with pytest.raises(FrozenInstanceError):
        settings.llm_provider = "other"


def test_storage_path_is_not_created_when_loading_settings(
    tmp_path: Path,
) -> None:
    storage_path = tmp_path / "qdrant-storage"

    settings = Settings.from_env(
        {"QDRANT_PERSIST_DIRECTORY": str(storage_path)}
    )

    assert settings.qdrant_persist_directory == storage_path
    assert not storage_path.exists()


def test_from_env_uses_supplied_mapping_without_mutating_it() -> None:
    environment = {
        "APP_ENV": "test",
        "CONTEXT_MAX_TOKENS": "1024",
    }
    original = environment.copy()

    settings = Settings.from_env(environment)

    assert settings.app_env == "test"
    assert settings.context_max_tokens == 1024
    assert environment == original