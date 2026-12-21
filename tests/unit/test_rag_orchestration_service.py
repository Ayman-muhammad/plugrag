
"""Unit tests for the application-level RAG orchestration service.

The tests exercise the real application services and domain contracts.
Only infrastructure boundaries are replaced with deterministic fakes.

Coverage:
    - Completed and incomplete generation.
    - Empty retrieval and context-budget exclusion.
    - Operational failures at retrieval, context assembly and generation.
    - Preservation of successfully produced upstream artifacts.
    - Propagation of unexpected exceptions and invalid provider responses.
    - Forwarding of retrieval filters and generation options.
    - Safe reuse of one orchestration service across concurrent executions.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import pytest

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
from plugrag.application.generation.rag_failure_stage import (
    RAGFailureStage,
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
from plugrag.domain.exceptions.operational import (
    PlugRAGOperationalError,
)
from plugrag.domain.models.chunk import Chunk
from plugrag.domain.models.embedded_chunk import EmbeddedChunk
from plugrag.domain.models.generation_request import GenerationRequest
from plugrag.domain.models.generation_response import (
    CompletionStatus,
    GenerationResponse,
)
from plugrag.domain.models.vector_search_filter import VectorSearchFilter
from plugrag.domain.models.vector_search_result import VectorSearchResult

# ---------------------------------------------------------------------------
# Infrastructure fakes
# ---------------------------------------------------------------------------


@dataclass
class FakeEmbedder:
    """Deterministic embedding adapter for retrieval tests."""

    vector: list[float] = field(default_factory=lambda: [0.1, 0.2])
    received_texts: list[list[str]] = field(default_factory=list)
    failure: Exception | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.received_texts.append(list(texts))

        if self.failure is not None:
            raise self.failure

        return [list(self.vector) for _ in texts]


@dataclass
class FakeVectorStore:
    """In-memory vector-store boundary with configurable search behavior."""

    results: tuple[VectorSearchResult, ...] = ()
    received_searches: list[dict[str, object]] = field(default_factory=list)
    failure: Exception | None = None

    def upsert(self, embedded_chunk: EmbeddedChunk) -> None:
        raise NotImplementedError

    def upsert_many(
        self,
        embedded_chunks: list[EmbeddedChunk],
    ) -> None:
        raise NotImplementedError

    def get(self, chunk_id: str) -> EmbeddedChunk | None:
        raise NotImplementedError

    def delete(self, chunk_id: str) -> bool:
        raise NotImplementedError

    def search(
        self,
        query_vector: list[float],
        limit: int = 5,
        filters=None,
        min_score: float | None = None,
    ) -> tuple[VectorSearchResult, ...]:
        self.received_searches.append(
            {
                "query_vector": list(query_vector),
                "limit": limit,
                "filters": filters,
                "min_score": min_score,
            }
        )

        if self.failure is not None:
            raise self.failure

        return self.results[:limit]

    @property
    def count(self) -> int:
        return len(self.results)

    def clear(self) -> None:
        self.results = ()


@dataclass
class FakeTokenCounter:
    """Predictable token counter for context assembly."""

    counter_id: str = "test-word-counter"
    is_exact: bool = True
    failure: Exception | None = None
    received_texts: list[str] = field(default_factory=list)

    def count_tokens(self, text: str) -> TokenCount:
        self.received_texts.append(text)

        if self.failure is not None:
            raise self.failure

        # A deterministic approximation is sufficient for these unit tests.
        count = len(text.split())

        return TokenCount(
            count=count,
            counter_id=self.counter_id,
            is_exact=self.is_exact,
        )


@dataclass
class FakeGenerationProvider:
    """Provider fake supporting successful and failed generation attempts."""

    response: GenerationResponse | object | None = None
    failure: Exception | None = None
    received_requests: list[GenerationRequest] = field(default_factory=list)

    def generate(self, request: GenerationRequest):
        self.received_requests.append(request)

        if self.failure is not None:
            raise self.failure

        if self.response is not None:
            return self.response

        return GenerationResponse(
            text="Generated answer grounded in the supplied evidence.",
            model_name="test-model",
            completion_status=CompletionStatus.COMPLETED,
        )


# ---------------------------------------------------------------------------
# Test data and service construction
# ---------------------------------------------------------------------------


def make_search_result(
    *,
    chunk_id: str = "chunk-001",
    content: str = "The system stores and retrieves useful evidence.",
    score: float = 0.91,
) -> VectorSearchResult:
    """Build a valid vector search result with realistic provenance."""

    chunk = Chunk(
        chunk_id=chunk_id,
        document_id="document-001",
        source="documents/architecture.md",
        content=content,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
        metadata={"section": "architecture"},
    )

    embedded_chunk = EmbeddedChunk(
        chunk=chunk,
        vector=(0.1, 0.2),
        model_name="test-embedding-model",
    )

    return VectorSearchResult(
        embedded_chunk=embedded_chunk,
        score=score,
    )


def make_service(
    *,
    results: tuple[VectorSearchResult, ...] | None = None,
    max_context_tokens: int = 1_000,
    vector_store_failure: Exception | None = None,
    token_counter_failure: Exception | None = None,
    generation_failure: Exception | None = None,
    generation_response: GenerationResponse | object | None = None,
):
    """Construct the real application pipeline with fake infrastructure."""

    vector_store = FakeVectorStore(
        results=results
        if results is not None
        else (make_search_result(),),
        failure=vector_store_failure,
    )

    embedder = FakeEmbedder()

    retrieval_service = VectorStoreService(
        vector_store=vector_store,
        embedder=embedder,
        model_name="test-embedding-model",
    )

    token_counter = FakeTokenCounter(
        failure=token_counter_failure,
    )

    context_service = ContextAssemblyService(
        token_counter=token_counter,
    )

    prompt_service = PromptConstructionService()

    prompt_template = PromptTemplate(
        template_id="test-rag-template",
        version="1.0",
        system_instruction="Answer using the supplied evidence.",
        user_prompt_template=(
            "Question: {query}\n"
            "Evidence: {context}\n"
            "Tone: {tone}"
        ),
    )

    generation_provider = FakeGenerationProvider(
        response=generation_response,
        failure=generation_failure,
    )

    service = RAGOrchestrationService(
        retrieval_service=retrieval_service,
        context_assembly_service=context_service,
        context_policy=ContextAssemblyPolicy(
            max_tokens=max_context_tokens,
        ),
        prompt_construction_service=prompt_service,
        prompt_template=prompt_template,
        generation_provider=generation_provider,
    )

    return service, {
        "vector_store": vector_store,
        "embedder": embedder,
        "token_counter": token_counter,
        "generation_provider": generation_provider,
    }


def make_request(
    *,
    query: str = "How does the system retrieve evidence?",
    retrieval_limit: int = 5,
    search_filter: VectorSearchFilter | None = None,
    min_score: float | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    timeout_seconds: float | None = None,
) -> RAGOrchestrationRequest:
    """Create a valid request with the template's additional variable."""

    return RAGOrchestrationRequest(
        query=query,
        retrieval_limit=retrieval_limit,
        search_filter=search_filter,
        min_score=min_score,
        prompt_variables={"tone": "concise"},
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
    )


# ---------------------------------------------------------------------------
# Successful execution
# ---------------------------------------------------------------------------


def test_execute_returns_completed_result_when_generation_completes():
    """A complete pipeline must retain all its successful artifacts."""

    service, dependencies = make_service()

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.COMPLETED
    assert result.is_successful
    assert result.has_evidence
    assert result.has_generation_output

    assert result.retrieval_results is not None
    assert len(result.retrieval_results) == 1

    assert result.retrieved_evidence is not None
    assert len(result.retrieved_evidence) == 1

    assert result.context_assembly is not None
    assert result.context_assembly.selected_count == 1

    assert result.rendered_prompt is not None
    assert "How does the system retrieve evidence?" in (
        result.rendered_prompt.prompt
    )

    assert result.generation is not None
    assert result.generation.status is GenerationStatus.COMPLETED
    assert result.generation.response is not None
    assert result.generation.response.model_name == "test-model"

    assert result.failure_stage is None
    assert result.error_type is None
    assert result.error_message is None

    assert len(dependencies["generation_provider"].received_requests) == 1


def test_execute_returns_incomplete_result_and_preserves_partial_output():
    """An incomplete provider response must remain available to callers."""

    response = GenerationResponse(
        text="The system retrieves evidence by",
        model_name="test-model",
        completion_status=CompletionStatus.INCOMPLETE,
        finish_reason="output_limit",
    )

    service, _ = make_service(generation_response=response)

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.INCOMPLETE
    assert not result.is_successful
    assert result.has_partial_output
    assert result.has_generation_output

    assert result.generation is not None
    assert result.generation.status is GenerationStatus.INCOMPLETE
    assert result.generation.response is response
    assert result.generation.response.text == (
        "The system retrieves evidence by"
    )


# ---------------------------------------------------------------------------
# No-evidence outcomes
# ---------------------------------------------------------------------------


def test_execute_returns_no_evidence_when_retrieval_is_empty():
    """An empty successful retrieval must not invoke generation."""

    service, dependencies = make_service(results=())

    result = service.execute(make_request())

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

    assert dependencies["generation_provider"].received_requests == []


def test_execute_returns_no_evidence_when_context_budget_excludes_all_items():
    """Retrieved evidence excluded by policy must not reach generation."""

    long_content = (
        "This evidence contains substantially more than one token "
        "and therefore cannot fit within the configured context budget."
    )

    service, dependencies = make_service(
        results=(make_search_result(content=long_content),),
        max_context_tokens=1,
    )

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.NO_EVIDENCE

    # Retrieval itself succeeded and its artifacts remain available.
    assert result.retrieval_results is not None
    assert len(result.retrieval_results) == 1

    assert result.retrieved_evidence is not None
    assert len(result.retrieved_evidence) == 1

    # Context assembly succeeded but excluded the oversized evidence.
    assert result.context_assembly is not None
    assert result.context_assembly.retrieved_count == 1
    assert result.context_assembly.selected_count == 0
    assert result.context_assembly.excluded_count == 1

    assert result.rendered_prompt is None
    assert result.generation is None
    assert dependencies["generation_provider"].received_requests == []


# ---------------------------------------------------------------------------
# Operational failures and artifact preservation
# ---------------------------------------------------------------------------


def test_execute_preserves_retrieval_failure_diagnostics():
    """A retrieval operational failure must stop the pipeline cleanly."""

    service, dependencies = make_service(
        vector_store_failure=PlugRAGOperationalError(
            "Vector storage is unavailable."
        ),
    )

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.FAILED
    assert result.failure_stage is RAGFailureStage.RETRIEVAL
    assert result.error_type == "PlugRAGOperationalError"
    assert "Vector storage is unavailable." in result.error_message

    assert result.retrieval_results is None
    assert result.retrieved_evidence is None
    assert result.context_assembly is None
    assert result.rendered_prompt is None
    assert result.generation is None

    assert dependencies["generation_provider"].received_requests == []


def test_execute_preserves_retrieval_artifacts_on_context_failure():
    """A context failure must retain successful retrieval and snapshots."""

    service, dependencies = make_service(
        token_counter_failure=PlugRAGOperationalError(
            "Token counting is unavailable."
        ),
    )

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.FAILED
    assert result.failure_stage is RAGFailureStage.CONTEXT_ASSEMBLY
    assert result.error_type == "PlugRAGOperationalError"
    assert "Token counting is unavailable." in result.error_message

    assert result.retrieval_results is not None
    assert len(result.retrieval_results) == 1

    assert result.retrieved_evidence is not None
    assert len(result.retrieved_evidence) == 1

    assert result.context_assembly is None
    assert result.rendered_prompt is None
    assert result.generation is None

    assert dependencies["generation_provider"].received_requests == []


def test_execute_preserves_upstream_artifacts_on_generation_failure():
    """A generation failure must retain context and the rendered prompt."""

    service, dependencies = make_service(
        generation_failure=PlugRAGOperationalError(
            "The generation provider is unavailable."
        ),
    )

    result = service.execute(make_request())

    assert result.status is RAGExecutionStatus.FAILED
    assert result.failure_stage is RAGFailureStage.GENERATION
    assert result.error_type == "PlugRAGOperationalError"
    assert "generation provider is unavailable" in result.error_message

    assert result.retrieval_results is not None
    assert result.retrieved_evidence is not None
    assert result.context_assembly is not None
    assert result.context_assembly.selected_count == 1
    assert result.rendered_prompt is not None

    assert result.generation is not None
    assert result.generation.status is GenerationStatus.FAILED
    assert result.generation.response is None
    assert result.generation.error_type == result.error_type
    assert result.generation.error_message == result.error_message

    assert len(dependencies["generation_provider"].received_requests) == 1


# ---------------------------------------------------------------------------
# Contract violations and unexpected exceptions
# ---------------------------------------------------------------------------


def test_execute_propagates_unexpected_retrieval_exception():
    """Unexpected retrieval exceptions must not become operational results."""

    service, _ = make_service(
        vector_store_failure=ValueError("Unexpected retrieval defect."),
    )

    with pytest.raises(ValueError, match="Unexpected retrieval defect"):
        service.execute(make_request())


def test_execute_propagates_unexpected_context_exception():
    """Unexpected context errors must remain visible to the caller."""

    service, _ = make_service(
        token_counter_failure=ValueError("Unexpected counting defect."),
    )

    with pytest.raises(ValueError, match="Unexpected counting defect"):
        service.execute(make_request())


def test_execute_propagates_unexpected_generation_exception():
    """Unexpected provider exceptions must not be silently normalized."""

    service, _ = make_service(
        generation_failure=ValueError("Unexpected provider defect."),
    )

    with pytest.raises(ValueError, match="Unexpected provider defect"):
        service.execute(make_request())


def test_execute_rejects_invalid_provider_response():
    """A provider violating its response contract must raise an error."""

    service, _ = make_service(
        generation_response={"text": "This is not a GenerationResponse."},
    )

    with pytest.raises(TypeError):
        service.execute(make_request())


# ---------------------------------------------------------------------------
# Request option forwarding
# ---------------------------------------------------------------------------


def test_execute_forwards_retrieval_and_generation_options():
    """Request options must reach the corresponding downstream services."""

    service, dependencies = make_service()

    request = make_request(
        query="Explain retrieval filtering.",
        retrieval_limit=3,
        min_score=0.72,
        temperature=0.4,
        max_output_tokens=256,
        timeout_seconds=12.5,
    )

    result = service.execute(request)

    assert result.status is RAGExecutionStatus.COMPLETED

    embedder = dependencies["embedder"]
    vector_store = dependencies["vector_store"]
    provider = dependencies["generation_provider"]

    assert embedder.received_texts == [
        ["Explain retrieval filtering."]
    ]

    assert len(vector_store.received_searches) == 1

    search_arguments = vector_store.received_searches[0]

    assert search_arguments["limit"] == 3
    assert search_arguments["min_score"] == pytest.approx(0.72)
    assert search_arguments["filters"] is None

    assert len(provider.received_requests) == 1

    generation_request = provider.received_requests[0]

    assert isinstance(generation_request, GenerationRequest)
    assert generation_request.temperature == pytest.approx(0.4)
    assert generation_request.max_output_tokens == 256
    assert generation_request.timeout_seconds == pytest.approx(12.5)
    assert generation_request.system_instruction == (
        "Answer using the supplied evidence."
    )

    assert "Explain retrieval filtering." in generation_request.prompt
    assert "Tone: concise" in generation_request.prompt


def test_execute_forwards_non_null_search_filter_unchanged():
    """The orchestration service must preserve the supplied filter object."""

    service, dependencies = make_service()

    search_filter = VectorSearchFilter(
        source="documents/architecture.md",
        metadata={
            "section": "architecture",
            "verified": True,
        },
    )

    request = make_request(search_filter=search_filter)

    result = service.execute(request)

    assert result.status is RAGExecutionStatus.COMPLETED

    vector_store = dependencies["vector_store"]

    assert len(vector_store.received_searches) == 1

    forwarded_filter = vector_store.received_searches[0]["filters"]

    # Identity proves the orchestration layer forwards the original
    # immutable domain object rather than reconstructing or modifying it.
    assert forwarded_filter is search_filter


# ---------------------------------------------------------------------------
# Concurrent service reuse
# ---------------------------------------------------------------------------


def test_service_can_be_reused_across_concurrent_executions():
    """Concurrent executions must not leak request-specific state."""

    service, dependencies = make_service()

    queries = [
        "Explain retrieval architecture.",
        "Explain context assembly.",
        "Explain prompt construction.",
        "Explain generation handling.",
    ]

    def execute_query(query: str):
        return service.execute(make_request(query=query))

    with ThreadPoolExecutor(max_workers=len(queries)) as executor:
        results = list(executor.map(execute_query, queries))

    assert len(results) == len(queries)

    for result, query in zip(results, queries, strict=True):
        assert result.status is RAGExecutionStatus.COMPLETED
        assert result.rendered_prompt is not None
        assert query in result.rendered_prompt.prompt

    provider_requests = dependencies[
        "generation_provider"
    ].received_requests

    assert len(provider_requests) == len(queries)

    generated_prompts = [
        request.prompt for request in provider_requests
    ]

    for query in queries:
        assert sum(query in prompt for prompt in generated_prompts) == 1
