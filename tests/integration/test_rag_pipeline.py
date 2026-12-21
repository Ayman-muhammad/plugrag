
"""Integration tests for the complete PlugRAG retrieval-augmented pipeline.

These tests exercise real application services and a real in-memory Qdrant
vector store. Only external model providers are replaced with deterministic
test doubles.

Covered integration boundaries:
    - Vector indexing and similarity retrieval through Qdrant.
    - Conversion of search results into immutable evidence snapshots.
    - Context assembly with source provenance.
    - Prompt construction using assembled evidence.
    - Generation-provider request and response contracts.
    - Real Qdrant filtering through the complete orchestration pipeline.
    - Correct handling of successful retrieval with no matching evidence.

No model downloads, network services, or persistent databases are required.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from qdrant_client import QdrantClient

from plugrag.application.context.context_assembly_policy import (
    ContextAssemblyPolicy,
)
from plugrag.application.context.context_assembly_service import (
    ContextAssemblyService,
)
from plugrag.application.context.token_counter import TokenCount
from plugrag.application.generation.generation_result import (
    GenerationStatus,
)
from plugrag.application.generation.rag_execution_status import (
    RAGExecutionStatus,
)
from plugrag.application.generation.rag_orchestration_request import (
    RAGOrchestrationRequest,
)
from plugrag.application.generation.rag_orchestration_service import (
    RAGOrchestrationService,
)
from plugrag.application.prompts.prompt_construction_service import (
    PromptConstructionService,
)
from plugrag.application.prompts.prompt_template import PromptTemplate
from plugrag.application.retrieval.vector_store_service import (
    VectorStoreService,
)
from plugrag.domain.models.chunk import Chunk
from plugrag.domain.models.embedded_chunk import EmbeddedChunk
from plugrag.domain.models.generation_request import GenerationRequest
from plugrag.domain.models.generation_response import (
    CompletionStatus,
    GenerationResponse,
)
from plugrag.domain.models.vector_search_filter import VectorSearchFilter
from plugrag.infrastructure.vectorstores.qdrant import QdrantVectorStore

# ---------------------------------------------------------------------------
# Deterministic infrastructure-boundary test doubles
# ---------------------------------------------------------------------------


@dataclass
class DeterministicEmbedder:
    """Provide stable query vectors without downloading an embedding model."""

    vector: list[float] = field(
        default_factory=lambda: [1.0, 0.0, 0.0]
    )
    received_texts: list[list[str]] = field(default_factory=list)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one deterministic vector for each supplied text."""

        self.received_texts.append(list(texts))

        return [
            list(self.vector)
            for _ in texts
        ]


@dataclass
class DeterministicTokenCounter:
    """Provide a predictable token-count approximation for integration tests."""

    counter_id: str = "integration-word-counter"
    received_texts: list[str] = field(default_factory=list)

    def count_tokens(self, text: str) -> TokenCount:
        """Count whitespace-separated words as a deterministic estimate."""

        self.received_texts.append(text)

        return TokenCount(
            count=len(text.split()),
            counter_id=self.counter_id,
            is_exact=False,
        )


@dataclass
class DeterministicGenerationProvider:
    """Capture normalized generation requests and return stable responses."""

    received_requests: list[GenerationRequest] = field(
        default_factory=list
    )

    def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:
        """Return a valid response consistent with the indexed evidence."""

        self.received_requests.append(request)

        return GenerationResponse(
            text=(
                "PlugRAG uses modular application services to coordinate "
                "retrieval, context assembly, prompt construction, "
                "and text generation."
            ),
            model_name="integration-test-generator",
            completion_status=CompletionStatus.COMPLETED,
            finish_reason="stop",
        )


# ---------------------------------------------------------------------------
# Real Qdrant and application-pipeline fixture
# ---------------------------------------------------------------------------


@dataclass
class RAGIntegrationEnvironment:
    """Expose the real pipeline and its observable test dependencies."""

    service: RAGOrchestrationService
    retrieval_service: VectorStoreService
    vector_store: QdrantVectorStore
    embedder: DeterministicEmbedder
    token_counter: DeterministicTokenCounter
    generation_provider: DeterministicGenerationProvider


@pytest.fixture
def rag_environment():
    """Create an isolated, real in-memory Qdrant-backed RAG pipeline."""

    # The client is injected into QdrantVectorStore. The test fixture owns
    # the client lifecycle and is therefore responsible for closing it.
    client = QdrantClient(":memory:")

    vector_store = QdrantVectorStore(
        vector_size=3,
        model_name="integration-test-embedding",
        collection_name="integration_test_chunks",
        client=client,
    )

    embedder = DeterministicEmbedder()

    retrieval_service = VectorStoreService(
        vector_store=vector_store,
        embedder=embedder,
        model_name="integration-test-embedding",
    )

    token_counter = DeterministicTokenCounter()

    context_service = ContextAssemblyService(
        token_counter=token_counter,
    )

    prompt_service = PromptConstructionService()

    prompt_template = PromptTemplate(
        template_id="integration-rag-template",
        version="1.0",
        system_instruction=(
            "Answer the question using only the supplied evidence. "
            "Do not invent unsupported facts."
        ),
        user_prompt_template=(
            "Question: {query}\n\n"
            "Retrieved evidence:\n"
            "{context}\n\n"
            "Response style: {tone}"
        ),
    )

    generation_provider = DeterministicGenerationProvider()

    service = RAGOrchestrationService(
        retrieval_service=retrieval_service,
        context_assembly_service=context_service,
        context_policy=ContextAssemblyPolicy(
            max_tokens=1_000,
            separator="\n\n",
            include_provenance=True,
        ),
        prompt_construction_service=prompt_service,
        prompt_template=prompt_template,
        generation_provider=generation_provider,
    )

    environment = RAGIntegrationEnvironment(
        service=service,
        retrieval_service=retrieval_service,
        vector_store=vector_store,
        embedder=embedder,
        token_counter=token_counter,
        generation_provider=generation_provider,
    )

    try:
        yield environment
    finally:
        # QdrantVectorStore does not own injected clients.
        client.close()


# ---------------------------------------------------------------------------
# Realistic document fixtures
# ---------------------------------------------------------------------------


def make_embedded_chunk(
    *,
    chunk_id: str,
    document_id: str,
    source: str,
    content: str,
    vector: tuple[float, ...],
    chunk_index: int = 0,
    metadata: dict | None = None,
) -> EmbeddedChunk:
    """Construct a valid document chunk and its deterministic embedding."""

    chunk = Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        source=source,
        content=content,
        chunk_index=chunk_index,
        start_char=0,
        end_char=len(content),
        metadata=metadata or {},
    )

    return EmbeddedChunk(
        chunk=chunk,
        vector=vector,
        model_name="integration-test-embedding",
    )


def index_sample_documents(
    retrieval_service: VectorStoreService,
) -> tuple[EmbeddedChunk, ...]:
    """Index realistic architecture and security evidence in Qdrant."""

    chunks = (
        make_embedded_chunk(
            chunk_id="architecture-chunk-001",
            document_id="architecture-document",
            source="documents/architecture.md",
            content=(
                "PlugRAG uses modular application services to coordinate "
                "retrieval, context assembly, prompt construction, "
                "and text generation."
            ),
            vector=(1.0, 0.0, 0.0),
            metadata={
                "section": "architecture",
                "verified": True,
            },
        ),
        make_embedded_chunk(
            chunk_id="security-chunk-001",
            document_id="security-document",
            source="documents/security.md",
            content=(
                "Security controls include access validation, "
                "input checking, and careful handling of application data."
            ),
            vector=(0.0, 1.0, 0.0),
            metadata={
                "section": "security",
                "verified": True,
            },
        ),
    )

    indexed_count = retrieval_service.index_chunks(chunks)

    assert indexed_count == len(chunks)

    return chunks


def make_request(
    *,
    query: str = "Explain the PlugRAG architecture.",
    retrieval_limit: int = 5,
    search_filter: VectorSearchFilter | None = None,
) -> RAGOrchestrationRequest:
    """Build a valid request matching the integration prompt template."""

    return RAGOrchestrationRequest(
        query=query,
        retrieval_limit=retrieval_limit,
        search_filter=search_filter,
        prompt_variables={
            "tone": "technical and concise",
        },
    )


# ---------------------------------------------------------------------------
# Complete real-infrastructure RAG pipeline
# ---------------------------------------------------------------------------


def test_complete_rag_pipeline_preserves_evidence_and_provenance(
    rag_environment: RAGIntegrationEnvironment,
) -> None:
    """Real Qdrant retrieval must feed the complete application pipeline."""

    indexed_chunks = index_sample_documents(
        rag_environment.retrieval_service
    )

    result = rag_environment.service.execute(
        make_request()
    )

    # 1. The complete pipeline must finish successfully.
    assert result.status is RAGExecutionStatus.COMPLETED
    assert result.is_successful

    # 2. Qdrant must return actual indexed search results.
    assert result.retrieval_results is not None
    assert len(result.retrieval_results) == 2

    retrieved_ids = [
        item.chunk_id
        for item in result.retrieval_results
    ]

    assert retrieved_ids[0] == "architecture-chunk-001"

    # The cosine similarity ranking must place the matching vector first.
    assert result.retrieval_results[0].score > (
        result.retrieval_results[1].score
    )

    # 3. Evidence snapshots must preserve original document provenance.
    assert result.retrieved_evidence is not None
    assert len(result.retrieved_evidence) == 2

    evidence_by_id = {
        evidence.chunk_id: evidence
        for evidence in result.retrieved_evidence
    }

    original_by_id = {
        chunk.chunk_id: chunk
        for chunk in indexed_chunks
    }

    for chunk_id, evidence in evidence_by_id.items():
        original = original_by_id[chunk_id]

        assert evidence.document_id == original.document_id
        assert evidence.source == original.source
        assert evidence.content == original.content
        assert evidence.chunk_index == original.chunk.chunk_index
        assert evidence.start_char == original.chunk.start_char
        assert evidence.end_char == original.chunk.end_char
        assert dict(evidence.metadata) == original.chunk.metadata

    # 4. Context assembly must select evidence and retain provenance.
    assert result.context_assembly is not None
    assert result.context_assembly.selected_count == 2
    assert result.context_assembly.excluded_count == 0
    assert result.context_assembly.max_tokens == 1_000
    assert result.context_assembly.is_estimated

    context = result.context_assembly.context

    assert "documents/architecture.md" in context
    assert "documents/security.md" in context
    assert "architecture-chunk-001" in context
    assert "security-chunk-001" in context

    assert (
        result.context_assembly.token_count
        <= result.context_assembly.max_tokens
    )

    # 5. Prompt construction must incorporate the original query and context.
    assert result.rendered_prompt is not None

    rendered_prompt = result.rendered_prompt

    assert rendered_prompt.template_id == "integration-rag-template"
    assert rendered_prompt.template_version == "1.0"

    assert "Explain the PlugRAG architecture." in rendered_prompt.prompt
    assert "documents/architecture.md" in rendered_prompt.prompt
    assert "Response style: technical and concise" in rendered_prompt.prompt

    assert rendered_prompt.system_instruction is not None
    assert "Do not invent unsupported facts" in (
        rendered_prompt.system_instruction
    )

    # 6. The provider must receive a valid normalized generation request.
    assert len(rag_environment.generation_provider.received_requests) == 1

    generation_request = (
        rag_environment.generation_provider.received_requests[0]
    )

    assert isinstance(generation_request, GenerationRequest)
    assert generation_request.prompt == rendered_prompt.prompt
    assert (
        generation_request.system_instruction
        == rendered_prompt.system_instruction
    )

    # 7. The normalized provider response must survive orchestration.
    assert result.generation is not None
    assert result.generation.status is GenerationStatus.COMPLETED

    response = result.generation.response

    assert response is not None
    assert response.model_name == "integration-test-generator"
    assert response.completion_status is CompletionStatus.COMPLETED
    assert "modular application services" in response.text

    # 8. The embedder and token counter must have participated in execution.
    assert rag_environment.embedder.received_texts == [
        ["Explain the PlugRAG architecture."]
    ]

    assert len(rag_environment.token_counter.received_texts) >= 1


# ---------------------------------------------------------------------------
# No-evidence behavior with real Qdrant
# ---------------------------------------------------------------------------


def test_empty_qdrant_collection_returns_no_evidence_without_generation(
    rag_environment: RAGIntegrationEnvironment,
) -> None:
    """An empty real collection must stop before prompt and generation."""

    assert rag_environment.vector_store.count == 0

    result = rag_environment.service.execute(
        make_request()
    )

    assert result.status is RAGExecutionStatus.NO_EVIDENCE
    assert not result.is_successful
    assert not result.has_evidence
    assert not result.has_generation_output

    assert result.retrieval_results == ()
    assert result.retrieved_evidence == ()

    assert result.context_assembly is not None
    assert result.context_assembly.retrieved_count == 0
    assert result.context_assembly.selected_count == 0

    assert result.rendered_prompt is None
    assert result.generation is None

    # Generation must never run without selected evidence.
    assert rag_environment.generation_provider.received_requests == []


# ---------------------------------------------------------------------------
# Actual Qdrant filter integration
# ---------------------------------------------------------------------------


def test_qdrant_filters_are_applied_through_rag_orchestration(
    rag_environment: RAGIntegrationEnvironment,
) -> None:
    """The orchestration filter must reach real Qdrant search semantics."""

    index_sample_documents(
        rag_environment.retrieval_service
    )

    search_filter = VectorSearchFilter(
        source="documents/security.md",
        metadata={
            "section": "security",
            "verified": True,
        },
    )

    result = rag_environment.service.execute(
        make_request(
            query="Explain the PlugRAG architecture.",
            search_filter=search_filter,
        )
    )

    assert result.status is RAGExecutionStatus.COMPLETED

    # The real Qdrant adapter must apply all supplied AND conditions.
    assert result.retrieval_results is not None
    assert len(result.retrieval_results) == 1

    retrieved = result.retrieval_results[0]

    assert retrieved.chunk_id == "security-chunk-001"
    assert retrieved.source == "documents/security.md"
    assert retrieved.embedded_chunk.chunk.metadata["section"] == "security"
    assert retrieved.embedded_chunk.chunk.metadata["verified"] is True

    # The filter must also be reflected in the evidence and assembled context.
    assert result.retrieved_evidence is not None
    assert len(result.retrieved_evidence) == 1
    assert result.retrieved_evidence[0].source == "documents/security.md"

    assert result.context_assembly is not None
    assert result.context_assembly.selected_count == 1
    assert "documents/security.md" in result.context_assembly.context
    assert "documents/architecture.md" not in (
        result.context_assembly.context
    )

    # The actual generation request must contain only filtered evidence.
    assert len(rag_environment.generation_provider.received_requests) == 1

    generation_request = (
        rag_environment.generation_provider.received_requests[0]
    )

    assert "documents/security.md" in generation_request.prompt
    assert "documents/architecture.md" not in generation_request.prompt
