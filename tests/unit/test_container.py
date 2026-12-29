"""
Unit tests for PlugRAG's production dependency composition root.

These tests verify dependency wiring, ingestion pipeline composition,
document-indexing composition, telemetry injection, configuration
compatibility, dependency-diagnostics composition, startup rollback,
and resource lifecycle without loading real models, contacting external
providers, or creating persistent storage.

The tests also enforce the ownership boundary: the composition root passes
telemetry to the application service but does not own its lifecycle.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, call

import pytest

import plugrag.bootstrap.container as container_module
from plugrag.bootstrap.container import (
    PlugRAGContainer,
    build_container,
)
from plugrag.bootstrap.dependency_diagnostics import (
    DependencyDiagnostics,
    DependencyStatus,
)
from plugrag.config.settings import Settings
from plugrag.observability.noop_telemetry import NoOpTelemetry


class LifecycleTrackingTelemetry(NoOpTelemetry):
    """No-op telemetry test double that exposes an observable shutdown hook."""

    def __init__(self) -> None:
        self.shutdown_calls = 0

    def shutdown(self) -> None:
        """Record an attempted lifecycle shutdown."""
        self.shutdown_calls += 1


def patch_composition_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    *,
    embedding_dimension: int = 384,
) -> dict[str, MagicMock]:
    """Replace external constructors with controlled test doubles."""

    embedder = MagicMock(name="embedder")
    embedder.embedding_dimension = embedding_dimension

    token_counter = MagicMock(name="token_counter")
    ollama_config = MagicMock(name="ollama_config")
    generation_provider = MagicMock(name="generation_provider")
    generation_provider.health_check.return_value = True

    vector_store = MagicMock(name="vector_store")
    vector_store.health_check.return_value = None

    vector_store_service = MagicMock(name="vector_store_service")
    document_indexing_service = MagicMock(
        name="document_indexing_service"
    )
    context_assembly_service = MagicMock(name="context_assembly_service")
    context_policy = MagicMock(name="context_policy")
    prompt_construction_service = MagicMock(
        name="prompt_construction_service"
    )
    rag_orchestration_service = MagicMock(
        name="rag_orchestration_service"
    )

    loader_registry = MagicMock(name="loader_registry")
    batch_ingestor = MagicMock(name="batch_ingestor")
    character_chunker = MagicMock(name="character_chunker")
    batch_chunker = MagicMock(name="batch_chunker")
    processing_pipeline = MagicMock(name="processing_pipeline")
    batch_embedding_service = MagicMock(name="batch_embedding_service")
    ingestion_pipeline = MagicMock(name="ingestion_pipeline")

    constructors = {
        "SentenceTransformerEmbedder": MagicMock(
            return_value=embedder
        ),
        "HuggingFaceTokenCounter": MagicMock(
            return_value=token_counter
        ),
        "OllamaConfig": MagicMock(return_value=ollama_config),
        "OllamaGenerationProvider": MagicMock(
            return_value=generation_provider
        ),
        "QdrantVectorStore": MagicMock(return_value=vector_store),
        "VectorStoreService": MagicMock(
            return_value=vector_store_service
        ),
        "DocumentIndexingService": MagicMock(
            return_value=document_indexing_service
        ),
        "build_default_loader_registry": MagicMock(
            return_value=loader_registry
        ),
        "BatchIngestor": MagicMock(return_value=batch_ingestor),
        "CharacterChunker": MagicMock(return_value=character_chunker),
        "BatchChunker": MagicMock(return_value=batch_chunker),
        "IngestionChunkingPipeline": MagicMock(
            return_value=processing_pipeline
        ),
        "BatchEmbeddingService": MagicMock(
            return_value=batch_embedding_service
        ),
        "IngestionChunkingEmbeddingPipeline": MagicMock(
            return_value=ingestion_pipeline
        ),
        "ContextAssemblyService": MagicMock(
            return_value=context_assembly_service
        ),
        "ContextAssemblyPolicy": MagicMock(
            return_value=context_policy
        ),
        "PromptConstructionService": MagicMock(
            return_value=prompt_construction_service
        ),
        "RAGOrchestrationService": MagicMock(
            return_value=rag_orchestration_service
        ),
    }

    for name, constructor in constructors.items():
        monkeypatch.setattr(
            container_module,
            name,
            constructor,
        )

    return {
        **constructors,
        "embedder": embedder,
        "token_counter": token_counter,
        "ollama_config": ollama_config,
        "generation_provider": generation_provider,
        "vector_store": vector_store,
        "vector_store_service": vector_store_service,
        "document_indexing_service": document_indexing_service,
        "loader_registry": loader_registry,
        "batch_ingestor": batch_ingestor,
        "character_chunker": character_chunker,
        "batch_chunker": batch_chunker,
        "processing_pipeline": processing_pipeline,
        "batch_embedding_service": batch_embedding_service,
        "ingestion_pipeline": ingestion_pipeline,
        "context_assembly_service": context_assembly_service,
        "context_policy": context_policy,
        "prompt_construction_service": prompt_construction_service,
        "rag_orchestration_service": rag_orchestration_service,
    }


def test_build_container_wires_production_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The composition root should construct and connect every dependency."""

    tokenizer_revision = "0123456789abcdef0123456789abcdef01234567"
    embedding_revision = "abcdef0123456789abcdef0123456789abcdef01"

    settings = Settings(
        tokenizer_revision=tokenizer_revision,
        embedding_revision=embedding_revision,
        embedding_local_files_only=False,
    )

    dependencies = patch_composition_dependencies(monkeypatch)

    container = build_container(settings)

    assert isinstance(container, PlugRAGContainer)
    assert container.settings is settings
    assert container.embedder is dependencies["embedder"]
    assert container.vector_store is dependencies["vector_store"]
    assert (
        container.vector_store_service
        is dependencies["vector_store_service"]
    )
    assert container.ingestion_pipeline is dependencies["ingestion_pipeline"]
    assert (
        container.document_indexing_service
        is dependencies["document_indexing_service"]
    )
    assert (
        container.context_assembly_service
        is dependencies["context_assembly_service"]
    )
    assert (
        container.prompt_construction_service
        is dependencies["prompt_construction_service"]
    )
    assert (
        container.generation_provider
        is dependencies["generation_provider"]
    )
    assert (
        container.rag_orchestration_service
        is dependencies["rag_orchestration_service"]
    )

    assert isinstance(
        container.dependency_diagnostics,
        DependencyDiagnostics,
    )

    dependencies["SentenceTransformerEmbedder"].assert_called_once_with(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
        revision=embedding_revision,
        local_files_only=False,
    )

    dependencies["HuggingFaceTokenCounter"].assert_called_once_with(
        model_name=settings.tokenizer_model,
        local_files_only=settings.tokenizer_local_files_only,
        revision=tokenizer_revision,
    )

    dependencies["OllamaConfig"].assert_called_once_with(
        base_url=settings.ollama_base_url,
        model_name=settings.llm_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )

    dependencies["OllamaGenerationProvider"].assert_called_once_with(
        config=dependencies["ollama_config"],
    )

    dependencies["QdrantVectorStore"].assert_called_once_with(
        vector_size=384,
        model_name=settings.embedding_model,
        path=settings.qdrant_persist_directory,
        collection_name=settings.qdrant_collection_name,
    )

    dependencies["VectorStoreService"].assert_called_once_with(
        vector_store=dependencies["vector_store"],
        embedder=dependencies["embedder"],
        model_name=settings.embedding_model,
    )

    dependencies["build_default_loader_registry"].assert_called_once_with()

    dependencies["BatchIngestor"].assert_called_once_with(
        registry=dependencies["loader_registry"],
    )

    dependencies["CharacterChunker"].assert_called_once_with(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    dependencies["BatchChunker"].assert_called_once_with(
        chunker=dependencies["character_chunker"],
    )

    dependencies["IngestionChunkingPipeline"].assert_called_once_with(
        ingestor=dependencies["batch_ingestor"],
        chunker=dependencies["batch_chunker"],
    )

    dependencies["BatchEmbeddingService"].assert_called_once_with(
        embedder=dependencies["embedder"],
        model_name=settings.embedding_model,
    )

    dependencies[
        "IngestionChunkingEmbeddingPipeline"
    ].assert_called_once_with(
        processing_pipeline=dependencies["processing_pipeline"],
        embedding_service=dependencies["batch_embedding_service"],
    )

    dependencies["DocumentIndexingService"].assert_called_once()

    indexing_call = dependencies[
        "DocumentIndexingService"
    ].call_args.kwargs

    assert indexing_call["pipeline"] is dependencies["ingestion_pipeline"]
    assert (
        indexing_call["vector_store_service"]
        is dependencies["vector_store_service"]
    )
    assert callable(indexing_call["remove_file"])

    dependencies["ContextAssemblyPolicy"].assert_called_once_with(
        max_tokens=settings.context_max_tokens,
    )

    dependencies["ContextAssemblyService"].assert_called_once_with(
        token_counter=dependencies["token_counter"],
    )

    dependencies["PromptConstructionService"].assert_called_once_with()

    dependencies["RAGOrchestrationService"].assert_called_once_with(
        retrieval_service=dependencies["vector_store_service"],
        context_assembly_service=dependencies[
            "context_assembly_service"
        ],
        context_policy=dependencies["context_policy"],
        prompt_construction_service=dependencies[
            "prompt_construction_service"
        ],
        prompt_template=container_module.GROUNDED_QA_PROMPT,
        generation_provider=dependencies["generation_provider"],
        telemetry=None,
    )


def test_document_indexing_service_receives_existing_pipeline_and_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Document indexing must reuse the composed ingestion and store services."""

    dependencies = patch_composition_dependencies(monkeypatch)

    build_container(Settings())

    dependencies["DocumentIndexingService"].assert_called_once()

    kwargs = dependencies["DocumentIndexingService"].call_args.kwargs

    assert kwargs["pipeline"] is dependencies["ingestion_pipeline"]
    assert (
        kwargs["vector_store_service"]
        is dependencies["vector_store_service"]
    )
    assert callable(kwargs["remove_file"])


def test_remove_stored_document_is_idempotent(
    tmp_path: Path,
) -> None:
    """The container's file-removal callback tolerates absent files."""

    stored_path = tmp_path / "stored-document.txt"
    stored_path.write_text("test document", encoding="utf-8")

    container_module._remove_stored_document(stored_path)

    assert not stored_path.exists()

    container_module._remove_stored_document(stored_path)

    assert not stored_path.exists()


def test_build_container_injects_supplied_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit telemetry must reach the orchestration service unchanged."""

    telemetry = NoOpTelemetry()
    dependencies = patch_composition_dependencies(monkeypatch)

    container = build_container(
        Settings(),
        telemetry=telemetry,
    )

    assert isinstance(container, PlugRAGContainer)
    assert (
        container.rag_orchestration_service
        is dependencies["rag_orchestration_service"]
    )

    dependencies["RAGOrchestrationService"].assert_called_once_with(
        retrieval_service=dependencies["vector_store_service"],
        context_assembly_service=dependencies[
            "context_assembly_service"
        ],
        context_policy=dependencies["context_policy"],
        prompt_construction_service=dependencies[
            "prompt_construction_service"
        ],
        prompt_template=container_module.GROUNDED_QA_PROMPT,
        generation_provider=dependencies["generation_provider"],
        telemetry=telemetry,
    )


def test_container_does_not_own_telemetry_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Container shutdown must not shut down application-owned telemetry."""

    telemetry = LifecycleTrackingTelemetry()
    dependencies = patch_composition_dependencies(monkeypatch)

    container = build_container(
        Settings(),
        telemetry=telemetry,
    )

    assert not hasattr(container, "telemetry")

    container.close()

    dependencies["vector_store"].close.assert_called_once_with()
    assert telemetry.shutdown_calls == 0


def test_build_container_does_not_execute_dependency_health_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Construction must compose diagnostics without executing health checks."""

    dependencies = patch_composition_dependencies(monkeypatch)

    container = build_container(Settings())

    dependencies["generation_provider"].health_check.assert_not_called()
    dependencies["vector_store"].health_check.assert_not_called()

    assert isinstance(
        container.dependency_diagnostics,
        DependencyDiagnostics,
    )


def test_container_dependency_diagnostics_reference_composed_adapters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Diagnostics must inspect the same adapters used by the container."""

    dependencies = patch_composition_dependencies(monkeypatch)

    container = build_container(Settings())

    result = container.dependency_diagnostics.check()

    assert result.status is DependencyStatus.HEALTHY
    assert result.ollama.status is DependencyStatus.HEALTHY
    assert result.qdrant.status is DependencyStatus.HEALTHY

    dependencies["generation_provider"].health_check.assert_called_once_with()
    dependencies["vector_store"].health_check.assert_called_once_with()


def test_build_container_exposes_configured_retrieval_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The container must expose the configured retrieval limit."""

    settings = Settings(retrieval_top_k=12)
    patch_composition_dependencies(monkeypatch)

    container = build_container(settings)

    assert container.retrieval_top_k == 12


def test_build_container_rejects_invalid_settings_argument() -> None:
    """The composition root must reject invalid settings objects."""

    with pytest.raises(
        TypeError,
        match="settings must be a Settings instance",
    ):
        build_container(object())  # type: ignore[arg-type]


def test_embedding_dimension_mismatch_prevents_qdrant_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Incompatible embeddings must fail before persistent storage opens."""

    settings = Settings(embedding_dimensions=768)
    dependencies = patch_composition_dependencies(
        monkeypatch,
        embedding_dimension=384,
    )

    with pytest.raises(
        ValueError,
        match="Embedding configuration mismatch",
    ):
        build_container(settings)

    dependencies["QdrantVectorStore"].assert_not_called()
    dependencies["HuggingFaceTokenCounter"].assert_not_called()
    dependencies["OllamaConfig"].assert_not_called()


def test_application_service_failure_closes_initialized_vector_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure after Qdrant initialization must roll back that resource."""

    dependencies = patch_composition_dependencies(monkeypatch)
    original_error = RuntimeError("Application service initialization failed")

    dependencies["VectorStoreService"].side_effect = original_error

    with pytest.raises(RuntimeError) as captured:
        build_container(Settings())

    assert captured.value is original_error
    dependencies["vector_store"].close.assert_called_once_with()


def test_ingestion_composition_failure_closes_initialized_vector_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed ingestion composition must release the initialized store."""

    dependencies = patch_composition_dependencies(monkeypatch)
    original_error = RuntimeError("Ingestion pipeline initialization failed")

    dependencies["IngestionChunkingEmbeddingPipeline"].side_effect = (
        original_error
    )

    with pytest.raises(RuntimeError) as captured:
        build_container(Settings())

    assert captured.value is original_error
    dependencies["vector_store"].close.assert_called_once_with()


def test_document_indexing_composition_failure_closes_initialized_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed indexing-service composition must roll back Qdrant."""

    dependencies = patch_composition_dependencies(monkeypatch)
    original_error = RuntimeError("Document indexing composition failed")

    dependencies["DocumentIndexingService"].side_effect = original_error

    with pytest.raises(RuntimeError) as captured:
        build_container(Settings())

    assert captured.value is original_error
    dependencies["vector_store"].close.assert_called_once_with()


def test_cleanup_failure_does_not_mask_original_startup_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cleanup failures must not replace the original startup exception."""

    dependencies = patch_composition_dependencies(monkeypatch)

    original_error = ValueError("Original construction failure")
    cleanup_error = RuntimeError("Qdrant cleanup failure")

    dependencies["VectorStoreService"].side_effect = original_error
    dependencies["vector_store"].close.side_effect = cleanup_error

    with pytest.raises(ValueError) as captured:
        build_container(Settings())

    assert captured.value is original_error
    dependencies["vector_store"].close.assert_called_once_with()


@pytest.mark.parametrize(
    "cleanup_exception_type",
    [
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_base_exception_during_cleanup_does_not_mask_startup_failure(
    monkeypatch: pytest.MonkeyPatch,
    cleanup_exception_type: type[BaseException],
) -> None:
    """Cleanup interruptions must preserve the original startup failure."""

    dependencies = patch_composition_dependencies(monkeypatch)

    original_error = RuntimeError("Original startup failure")
    cleanup_error = cleanup_exception_type("Cleanup interruption")

    dependencies["VectorStoreService"].side_effect = original_error
    dependencies["vector_store"].close.side_effect = cleanup_error

    with pytest.raises(RuntimeError) as captured:
        build_container(Settings())

    assert captured.value is original_error
    dependencies["vector_store"].close.assert_called_once_with()


def test_container_close_is_idempotent() -> None:
    """Successful shutdown must not close the resource more than once."""

    vector_store = MagicMock(name="vector_store")
    generation_provider = MagicMock(name="generation_provider")

    diagnostics = DependencyDiagnostics(
        generation_provider=generation_provider,
        vector_store=vector_store,
    )

    container = PlugRAGContainer(
        settings=Settings(),
        embedder=object(),  # type: ignore[arg-type]
        vector_store=vector_store,
        vector_store_service=object(),  # type: ignore[arg-type]
        ingestion_pipeline=object(),  # type: ignore[arg-type]
        document_indexing_service=object(),  # type: ignore[arg-type]
        context_assembly_service=object(),  # type: ignore[arg-type]
        prompt_construction_service=object(),  # type: ignore[arg-type]
        generation_provider=generation_provider,
        rag_orchestration_service=object(),  # type: ignore[arg-type]
        dependency_diagnostics=diagnostics,
    )

    assert container.is_closed is False

    container.close()
    container.close()

    vector_store.close.assert_called_once_with()
    generation_provider.health_check.assert_not_called()
    vector_store.health_check.assert_not_called()

    assert container.is_closed is True


def test_container_can_retry_close_after_cleanup_failure() -> None:
    """A failed shutdown must leave the container eligible for retry."""

    vector_store = MagicMock(name="vector_store")
    vector_store.close.side_effect = [
        RuntimeError("Temporary cleanup failure"),
        None,
    ]
    generation_provider = MagicMock(name="generation_provider")

    diagnostics = DependencyDiagnostics(
        generation_provider=generation_provider,
        vector_store=vector_store,
    )

    container = PlugRAGContainer(
        settings=Settings(),
        embedder=object(),  # type: ignore[arg-type]
        vector_store=vector_store,
        vector_store_service=object(),  # type: ignore[arg-type]
        ingestion_pipeline=object(),  # type: ignore[arg-type]
        document_indexing_service=object(),  # type: ignore[arg-type]
        context_assembly_service=object(),  # type: ignore[arg-type]
        prompt_construction_service=object(),  # type: ignore[arg-type]
        generation_provider=generation_provider,
        rag_orchestration_service=object(),  # type: ignore[arg-type]
        dependency_diagnostics=diagnostics,
    )

    with pytest.raises(
        RuntimeError,
        match="Temporary cleanup failure",
    ):
        container.close()

    assert container.is_closed is False

    container.close()

    assert vector_store.close.call_args_list == [
        call(),
        call(),
    ]
    assert container.is_closed is True

    generation_provider.health_check.assert_not_called()
    vector_store.health_check.assert_not_called()


def test_container_does_not_close_resources_after_successful_shutdown() -> None:
    """A closed container must preserve its closed state."""

    vector_store = MagicMock(name="vector_store")
    generation_provider = MagicMock(name="generation_provider")

    diagnostics = DependencyDiagnostics(
        generation_provider=generation_provider,
        vector_store=vector_store,
    )

    container = PlugRAGContainer(
        settings=Settings(),
        embedder=object(),  # type: ignore[arg-type]
        vector_store=vector_store,
        vector_store_service=object(),  # type: ignore[arg-type]
        ingestion_pipeline=object(),  # type: ignore[arg-type]
        document_indexing_service=object(),  # type: ignore[arg-type]
        context_assembly_service=object(),  # type: ignore[arg-type]
        prompt_construction_service=object(),  # type: ignore[arg-type]
        generation_provider=generation_provider,
        rag_orchestration_service=object(),  # type: ignore[arg-type]
        dependency_diagnostics=diagnostics,
    )

    container.close()

    assert container.is_closed is True
    assert container.retrieval_top_k == container.settings.retrieval_top_k

    generation_provider.health_check.assert_not_called()
    vector_store.health_check.assert_not_called()