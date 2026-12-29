"""
Production dependency composition for PlugRAG.

This module is the composition root for infrastructure adapters and
application services.

Responsibilities:
    - Construct production infrastructure adapters.
    - Validate compatibility between embedding model and vector storage.
    - Wire infrastructure adapters into application services.
    - Compose document ingestion, chunking, and embedding.
    - Compose document indexing and storage cleanup.
    - Compose internal dependency diagnostics.
    - Own the lifecycle of resources that expose explicit cleanup methods.
    - Roll back partially completed construction when initialization fails.

Architectural boundaries:
    - Domain and application modules remain independent of this module.
    - Infrastructure adapters are instantiated only at this boundary.
    - Dependency diagnostics inspect infrastructure capabilities without
      taking ownership of the inspected adapters.
    - The FastAPI application factory manages the container's lifetime.
    - Telemetry lifecycle remains owned by the application factory.
    - HTTP concerns do not belong in this module.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from plugrag.application.chunking.batch_chunker import BatchChunker
from plugrag.application.chunking.character_chunker import CharacterChunker
from plugrag.application.context.context_assembly_policy import (
    ContextAssemblyPolicy,
)
from plugrag.application.context.context_assembly_service import (
    ContextAssemblyService,
)
from plugrag.application.embeddings.batch_embedding_service import (
    BatchEmbeddingService,
)
from plugrag.application.generation.rag_orchestration_service import (
    RAGOrchestrationService,
)
from plugrag.application.ingestion.batch_ingestor import BatchIngestor
from plugrag.application.ingestion.default_registry import (
    build_default_loader_registry,
)
from plugrag.application.ingestion.document_indexing_service import (
    DocumentIndexingService,
)
from plugrag.application.ingestion.loader_registry import (
    DocumentLoaderRegistry,
)
from plugrag.application.pipeline.ingestion_chunking_embedding_pipeline import (
    IngestionChunkingEmbeddingPipeline,
)
from plugrag.application.pipeline.ingestion_chunking_pipeline import (
    IngestionChunkingPipeline,
)
from plugrag.application.prompts.prompt_construction_service import (
    PromptConstructionService,
)
from plugrag.application.retrieval.vector_store_service import (
    VectorStoreService,
)
from plugrag.bootstrap.default_prompts import GROUNDED_QA_PROMPT
from plugrag.bootstrap.dependency_diagnostics import DependencyDiagnostics
from plugrag.config.settings import Settings
from plugrag.infrastructure.embeddings.sentence_transformer import (
    SentenceTransformerEmbedder,
)
from plugrag.infrastructure.llms.ollama_config import OllamaConfig
from plugrag.infrastructure.llms.ollama_generation_provider import (
    OllamaGenerationProvider,
)
from plugrag.infrastructure.tokenizers.huggingface_token_counter import (
    HuggingFaceTokenCounter,
)
from plugrag.infrastructure.vectorstores.qdrant import QdrantVectorStore
from plugrag.observability.telemetry import Telemetry


def _remove_stored_document(path: Path) -> None:
    """
    Remove one stored upload without failing when it is already absent.

    The document-indexing service receives this callback rather than
    depending directly on a filesystem storage implementation.
    """

    path.unlink(missing_ok=True)


@dataclass(slots=True)
class PlugRAGContainer:
    """
    Hold the fully composed production application dependencies.

    The container retains important application and infrastructure
    objects for the lifetime of the application.

    DependencyDiagnostics is a lightweight coordinator. It references
    the already-composed generation provider and vector store but does
    not own, initialize, or close either adapter.

    QdrantVectorStore is the only currently composed resource with an
    explicit close contract. Its ownership is transferred to this
    container after successful construction.

    Telemetry is injected into the orchestration service but remains
    owned by the application factory. It is deliberately not a container
    resource and is never initialized or shut down here.

    The document loader registry is shared by the ingestion pipeline
    and the HTTP upload interface. It is retained here so supported
    document extensions have a single source of truth.
    """

    settings: Settings
    embedder: SentenceTransformerEmbedder
    vector_store: QdrantVectorStore
    vector_store_service: VectorStoreService
    ingestion_pipeline: IngestionChunkingEmbeddingPipeline
    document_indexing_service: DocumentIndexingService
    context_assembly_service: ContextAssemblyService
    prompt_construction_service: PromptConstructionService
    generation_provider: OllamaGenerationProvider
    rag_orchestration_service: RAGOrchestrationService
    dependency_diagnostics: DependencyDiagnostics

    # Production composition always supplies the registry. The default
    # preserves compatibility with integrations and tests that directly
    # construct a container instead of using build_container().
    document_loader_registry: DocumentLoaderRegistry | None = None

    _closed: bool = field(default=False, init=False, repr=False)

    @property
    def retrieval_top_k(self) -> int:
        """Expose the configured default retrieval limit."""

        return self.settings.retrieval_top_k

    @property
    def is_closed(self) -> bool:
        """Report whether container shutdown completed successfully."""

        return self._closed

    def close(self) -> None:
        """
        Release resources owned by this container.

        The operation is idempotent after successful cleanup.

        If Qdrant raises during shutdown, the exception is propagated
        and the container remains eligible for a subsequent cleanup
        attempt.

        DependencyDiagnostics is deliberately not closed here because
        it does not own the adapters it inspects.

        Telemetry is deliberately not closed here because its lifecycle
        belongs to the FastAPI application factory.
        """

        if self._closed:
            return

        self.vector_store.close()
        self._closed = True


def build_container(
    settings: Settings,
    *,
    telemetry: Telemetry | None = None,
) -> PlugRAGContainer:
    """
    Construct the complete production dependency graph.

    Args:
        settings:
            Previously validated immutable application settings.
        telemetry:
            Optional application-owned telemetry implementation.
            When supplied, it is injected into RAG orchestration.
            Its initialization and shutdown remain the responsibility
            of the caller. When omitted, the orchestration service
            retains its own NoOpTelemetry default.

    Returns:
        A container owning the composed application dependencies.

    Raises:
        TypeError:
            If settings is not a Settings instance.
        ValueError:
            If the loaded embedding model's dimension does not match
            the configured vector dimension.
        Exception:
            If an infrastructure adapter or application service
            cannot be initialized. The original exception propagates.

    Construction order:
        1. Validate the settings argument.
        2. Load the embedding model.
        3. Verify the model's actual embedding dimension.
        4. Load the configured tokenizer and revision.
        5. Construct the generation provider.
        6. Initialize the persistent Qdrant vector store.
        7. Compose dependency diagnostics.
        8. Compose retrieval and ingestion application services.
        9. Compose document indexing.
       10. Compose context and generation orchestration services.
       11. Transfer resource ownership to the returned container.

    Dependency diagnostics:
        The coordinator is composed during startup but does not execute
        health checks. Callers must explicitly invoke its check() method.

    Startup rollback:
        If construction fails after Qdrant initialization, the
        internally owned Qdrant client is closed before the original
        exception is propagated. Cleanup failures cannot replace the
        original construction exception.

    Telemetry ownership:
        This function only injects the supplied telemetry implementation.
        It never initializes, shuts down, or otherwise assumes ownership
        of telemetry resources.
    """

    if not isinstance(settings, Settings):
        raise TypeError("settings must be a Settings instance.")

    if telemetry is not None and not isinstance(telemetry, Telemetry):
        raise TypeError("telemetry must satisfy the Telemetry protocol.")

    # ------------------------------------------------------------------
    # 1. Embedding infrastructure
    # ------------------------------------------------------------------

    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
        revision=settings.embedding_revision,
        local_files_only=settings.embedding_local_files_only,
    )

    actual_dimension = embedder.embedding_dimension

    if actual_dimension != settings.embedding_dimensions:
        raise ValueError(
            "Embedding configuration mismatch: "
            f"settings specify {settings.embedding_dimensions} dimensions, "
            f"but model {settings.embedding_model!r} reports "
            f"{actual_dimension} dimensions."
        )

    # ------------------------------------------------------------------
    # 2. Token-counting infrastructure
    # ------------------------------------------------------------------

    token_counter = HuggingFaceTokenCounter(
        model_name=settings.tokenizer_model,
        local_files_only=settings.tokenizer_local_files_only,
        revision=settings.tokenizer_revision,
    )

    # ------------------------------------------------------------------
    # 3. Generation infrastructure
    # ------------------------------------------------------------------

    ollama_config = OllamaConfig(
        base_url=settings.ollama_base_url,
        model_name=settings.llm_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )

    generation_provider = OllamaGenerationProvider(
        config=ollama_config,
    )

    # ------------------------------------------------------------------
    # 4. Persistent vector storage and dependency diagnostics
    # ------------------------------------------------------------------

    vector_store: QdrantVectorStore | None = None

    try:
        vector_store = QdrantVectorStore(
            vector_size=actual_dimension,
            model_name=settings.embedding_model,
            path=settings.qdrant_persist_directory,
            collection_name=settings.qdrant_collection_name,
        )

        dependency_diagnostics = DependencyDiagnostics(
            generation_provider=generation_provider,
            vector_store=vector_store,
        )

        # --------------------------------------------------------------
        # 5. Retrieval application service
        # --------------------------------------------------------------

        vector_store_service = VectorStoreService(
            vector_store=vector_store,
            embedder=embedder,
            model_name=settings.embedding_model,
        )

        # --------------------------------------------------------------
        # 6. Document ingestion application pipeline
        # --------------------------------------------------------------

        # Construct the registry once. Both the ingestion pipeline and
        # the API upload dependency use this exact instance.
        loader_registry = build_default_loader_registry()

        batch_ingestor = BatchIngestor(
            registry=loader_registry,
        )

        character_chunker = CharacterChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        batch_chunker = BatchChunker(
            chunker=character_chunker,
        )

        processing_pipeline = IngestionChunkingPipeline(
            ingestor=batch_ingestor,
            chunker=batch_chunker,
        )

        batch_embedding_service = BatchEmbeddingService(
            embedder=embedder,
            model_name=settings.embedding_model,
        )

        ingestion_pipeline = IngestionChunkingEmbeddingPipeline(
            processing_pipeline=processing_pipeline,
            embedding_service=batch_embedding_service,
        )

        # --------------------------------------------------------------
        # 7. Document indexing application service
        # --------------------------------------------------------------

        document_indexing_service = DocumentIndexingService(
            pipeline=ingestion_pipeline,
            vector_store_service=vector_store_service,
            remove_file=_remove_stored_document,
        )

        # --------------------------------------------------------------
        # 8. Context and generation application services
        # --------------------------------------------------------------

        context_assembly_policy = ContextAssemblyPolicy(
            max_tokens=settings.context_max_tokens,
        )

        context_assembly_service = ContextAssemblyService(
            token_counter=token_counter,
        )

        prompt_construction_service = PromptConstructionService()

        rag_orchestration_service = RAGOrchestrationService(
            retrieval_service=vector_store_service,
            context_assembly_service=context_assembly_service,
            context_policy=context_assembly_policy,
            prompt_construction_service=prompt_construction_service,
            prompt_template=GROUNDED_QA_PROMPT,
            generation_provider=generation_provider,
            telemetry=telemetry,
        )

        # --------------------------------------------------------------
        # 9. Ownership transfer
        # --------------------------------------------------------------

        return PlugRAGContainer(
            settings=settings,
            embedder=embedder,
            vector_store=vector_store,
            vector_store_service=vector_store_service,
            ingestion_pipeline=ingestion_pipeline,
            document_indexing_service=document_indexing_service,
            context_assembly_service=context_assembly_service,
            prompt_construction_service=prompt_construction_service,
            generation_provider=generation_provider,
            rag_orchestration_service=rag_orchestration_service,
            dependency_diagnostics=dependency_diagnostics,
            document_loader_registry=loader_registry,
        )

    except Exception:
        # If Qdrant was initialized, construction still owns it.
        # Close it before propagating the original failure.
        #
        # BaseException is intentional here: cleanup must not allow
        # KeyboardInterrupt or SystemExit from close() to replace the
        # original construction exception already being propagated.
        if vector_store is not None:
            with suppress(BaseException):
                vector_store.close()

        raise


__all__ = [
    "PlugRAGContainer",
    "build_container",
]
