"""HTTP contract tests for the PlugRAG API router."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from plugrag.api.dependencies import (
    get_default_retrieval_limit,
    get_rag_orchestration_service,
    get_vector_store_service,
)
from plugrag.api.router import router
from plugrag.application.context.context_assembly_policy import (
    ContextAssemblyPolicy,
)
from plugrag.application.context.context_assembly_service import (
    ContextAssemblyService,
)
from plugrag.application.context.token_counter import TokenCount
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
from plugrag.domain.exceptions import VectorStoreError
from plugrag.domain.models.generation_response import (
    CompletionStatus,
    GenerationResponse,
)

TEST_RETRIEVAL_DEFAULT = 7

_vector_store_service_test_dependency = Depends(
    get_vector_store_service
)


class FakeVectorStore:
    """Minimal vector-store collaborator for HTTP tests."""

    def __init__(self, results: list[Any] | None = None) -> None:
        self.results = results if results is not None else []
        self.search_limits: list[int] = []
        self.deleted_document_ids: list[str] = []

    def search(self, *args: Any, **kwargs: Any) -> list[Any]:
        """Capture the requested limit and return configured results."""

        limit = kwargs.get("limit")

        if limit is not None:
            self.search_limits.append(limit)

        return self.results

    def upsert(self, *args: Any, **kwargs: Any) -> None:
        return None

    def upsert_many(self, *args: Any, **kwargs: Any) -> None:
        return None

    def get(self, *args: Any, **kwargs: Any) -> Any:
        return None

    def delete(self, *args: Any, **kwargs: Any) -> None:
        return None

    def delete_by_document_id(self, document_id: str) -> None:
        """Capture document-level deletion requests."""

        self.deleted_document_ids.append(document_id)

    def count(self) -> int:
        return len(self.results)

    def clear(self) -> None:
        self.results.clear()


class FakeEmbedder:
    """Deterministic embedder that avoids external model loading."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class FakeTokenCounter:
    """Deterministic character-based token-count estimator."""

    counter_id = "test-character-estimator-v1"

    def count_tokens(self, text: str) -> TokenCount:
        return TokenCount(
            count=len(text),
            counter_id=self.counter_id,
            is_exact=False,
        )


class FakeGenerationProvider:
    """Deterministic generation provider."""

    def generate(self, request: Any) -> GenerationResponse:
        return GenerationResponse(
            text="The answer is supported by the retrieved evidence.",
            model_name="test-model",
            completion_status=CompletionStatus.COMPLETED,
        )


class FailingVectorStore(FakeVectorStore):
    """Vector store that raises a recognized operational failure."""

    def search(self, *args: Any, **kwargs: Any) -> list[Any]:
        raise VectorStoreError("Internal database connection details")

    def delete_by_document_id(self, document_id: str) -> None:
        """Raise an operational failure containing private diagnostics."""

        raise VectorStoreError("Internal database connection details")


def build_service(
    *,
    vector_store: Any | None = None,
) -> RAGOrchestrationService:
    """Build the real orchestration service with test collaborators."""

    retrieval_service = VectorStoreService(
        vector_store=(
            vector_store
            if vector_store is not None
            else FakeVectorStore()
        ),
        embedder=FakeEmbedder(),
        model_name="test-embedding-model",
    )

    context_service = ContextAssemblyService(
        token_counter=FakeTokenCounter(),
    )

    return RAGOrchestrationService(
        retrieval_service=retrieval_service,
        context_assembly_service=context_service,
        context_policy=ContextAssemblyPolicy(max_tokens=1000),
        prompt_construction_service=PromptConstructionService(),
        prompt_template=PromptTemplate(
            template_id="http-test",
            version="1",
            user_prompt_template=(
                "Answer the question using this evidence:\n\n"
                "{context}\n\nQuestion: {query}"
            ),
        ),
        generation_provider=FakeGenerationProvider(),
    )


def build_vector_store_service(
    vector_store: Any | None = None,
) -> VectorStoreService:
    """Build the real application service for document lifecycle tests."""

    return VectorStoreService(
        vector_store=(
            vector_store
            if vector_store is not None
            else FakeVectorStore()
        ),
        embedder=FakeEmbedder(),
        model_name="test-embedding-model",
    )


def create_test_app(
    service: RAGOrchestrationService | None = None,
    *,
    retrieval_top_k: Any = TEST_RETRIEVAL_DEFAULT,
    vector_store_service: VectorStoreService | None = None,
) -> FastAPI:
    """Create an isolated FastAPI application for HTTP tests.

    Runtime configuration and application services are explicitly
    supplied just as the production composition root supplies them
    before serving requests.
    """

    app = FastAPI()
    app.include_router(router)

    app.state.retrieval_top_k = retrieval_top_k

    if service is not None:
        app.state.rag_orchestration_service = service

    if vector_store_service is not None:
        app.state.container = SimpleNamespace(
            vector_store_service=vector_store_service,
        )

    return app


def test_health_endpoint_returns_process_health() -> None:
    """The health endpoint does not require infrastructure."""

    client = TestClient(create_test_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "service": "plugrag-api",
    }


def test_query_endpoint_returns_service_unavailable_without_service() -> None:
    """An uncomposed application must not accept RAG requests."""

    client = TestClient(create_test_app())

    response = client.post(
        "/v1/rag/query",
        json={"query": "What does the document explain?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "rag_service_unavailable"


def test_query_endpoint_returns_validated_rag_response() -> None:
    """A valid HTTP request traverses the real orchestration pipeline."""

    vector_store = FakeVectorStore()
    service = build_service(vector_store=vector_store)
    client = TestClient(create_test_app(service))

    response = client.post(
        "/v1/rag/query",
        json={"query": "What does the document explain?"},
    )

    # Empty retrieval is a successful NO_EVIDENCE outcome.
    assert response.status_code == 200
    assert response.json()["status"] == "no_evidence"
    assert response.json()["answer"] is None

    # The configured default must reach the actual vector-store adapter.
    assert vector_store.search_limits == [TEST_RETRIEVAL_DEFAULT]


def test_query_endpoint_uses_configured_default_when_limit_is_omitted() -> None:
    """Omitting retrieval_limit uses the deployment configuration."""

    vector_store = FakeVectorStore()
    service = build_service(vector_store=vector_store)
    client = TestClient(
        create_test_app(
            service,
            retrieval_top_k=11,
        )
    )

    response = client.post(
        "/v1/rag/query",
        json={"query": "Explain the document."},
    )

    assert response.status_code == 200
    assert vector_store.search_limits == [11]


def test_query_endpoint_uses_configured_default_when_limit_is_null() -> None:
    """An explicit JSON null has the same semantics as omission."""

    vector_store = FakeVectorStore()
    service = build_service(vector_store=vector_store)
    client = TestClient(
        create_test_app(
            service,
            retrieval_top_k=9,
        )
    )

    response = client.post(
        "/v1/rag/query",
        json={
            "query": "Explain the document.",
            "retrieval_limit": None,
        },
    )

    assert response.status_code == 200
    assert vector_store.search_limits == [9]


def test_query_endpoint_explicit_limit_overrides_configured_default() -> None:
    """A client-supplied retrieval limit takes precedence."""

    vector_store = FakeVectorStore()
    service = build_service(vector_store=vector_store)
    client = TestClient(
        create_test_app(
            service,
            retrieval_top_k=11,
        )
    )

    response = client.post(
        "/v1/rag/query",
        json={
            "query": "Explain the document.",
            "retrieval_limit": 3,
        },
    )

    assert response.status_code == 200
    assert vector_store.search_limits == [3]


def test_query_endpoint_rejects_invalid_request() -> None:
    """Invalid external input is rejected before orchestration."""

    client = TestClient(create_test_app(build_service()))

    response = client.post(
        "/v1/rag/query",
        json={"query": "   "},
    )

    assert response.status_code == 422


def test_query_endpoint_sanitizes_operational_failure() -> None:
    """Provider and storage diagnostics must not leak through HTTP."""

    service = build_service(
        vector_store=FailingVectorStore(),
    )
    client = TestClient(create_test_app(service))

    response = client.post(
        "/v1/rag/query",
        json={"query": "What does the document explain?"},
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["status"] == "failed"
    assert payload["failure"]["stage"] == "retrieval"
    assert payload["failure"]["code"] == "rag_operation_failed"

    assert "Internal database connection details" not in response.text


def test_query_endpoint_returns_unavailable_for_missing_retrieval_config() -> None:
    """Missing runtime retrieval configuration must fail safely."""

    app = create_test_app(build_service())
    del app.state.retrieval_top_k

    response = TestClient(app).post(
        "/v1/rag/query",
        json={"query": "Explain the document."},
    )

    assert response.status_code == 503
    assert (
        response.json()["detail"]["code"]
        == "retrieval_configuration_unavailable"
    )


@pytest.mark.parametrize(
    "invalid_limit",
    [
        0,
        -1,
        True,
        False,
        1.5,
        "5",
        None,
    ],
)
def test_query_endpoint_returns_unavailable_for_invalid_retrieval_config(
    invalid_limit: Any,
) -> None:
    """Invalid configured retrieval limits must not reach orchestration."""

    app = create_test_app(
        build_service(),
        retrieval_top_k=invalid_limit,
    )

    response = TestClient(app).post(
        "/v1/rag/query",
        json={"query": "Explain the document."},
    )

    assert response.status_code == 503
    assert (
        response.json()["detail"]["code"]
        == "retrieval_configuration_unavailable"
    )


def test_dependency_override_can_supply_service() -> None:
    """FastAPI dependency overrides remain available to application tests."""

    app = create_test_app()
    service = build_service()

    app.dependency_overrides[
        get_rag_orchestration_service
    ] = lambda: service

    client = TestClient(app)

    response = client.post(
        "/v1/rag/query",
        json={"query": "What does the document explain?"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "no_evidence"


def test_retrieval_configuration_dependency_returns_configured_value() -> None:
    """FastAPI must resolve the actual retrieval configuration dependency."""

    app = create_test_app(retrieval_top_k=13)

    def read_retrieval_default(
        retrieval_limit: int = Depends(get_default_retrieval_limit),
    ) -> dict[str, int]:
        """Expose the resolved dependency value for this isolated test."""

        return {"retrieval_top_k": retrieval_limit}

    app.add_api_route(
        "/test/retrieval-default",
        read_retrieval_default,
        methods=["GET"],
    )

    response = TestClient(app).get("/test/retrieval-default")

    assert response.status_code == 200
    assert response.json() == {"retrieval_top_k": 13}


def test_delete_document_returns_no_content_and_delegates_to_service() -> None:
    """Document deletion must use the application service."""

    vector_store = FakeVectorStore()
    service = build_vector_store_service(vector_store)
    client = TestClient(
        create_test_app(vector_store_service=service),
    )

    response = client.delete("/v1/documents/document-123")

    assert response.status_code == 204
    assert response.content == b""
    assert vector_store.deleted_document_ids == ["document-123"]


def test_delete_unknown_document_returns_no_content() -> None:
    """An unknown document ID is an idempotent successful deletion."""

    vector_store = FakeVectorStore()
    service = build_vector_store_service(vector_store)
    client = TestClient(
        create_test_app(vector_store_service=service),
    )

    response = client.delete("/v1/documents/unknown-document")

    assert response.status_code == 204
    assert vector_store.deleted_document_ids == ["unknown-document"]


def test_delete_document_rejects_blank_document_id() -> None:
    """Whitespace-only document IDs must be rejected at the HTTP boundary."""

    vector_store = FakeVectorStore()
    service = build_vector_store_service(vector_store)
    client = TestClient(
        create_test_app(vector_store_service=service),
    )

    response = client.delete("/v1/documents/%20%20%20")

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_document_id"
    assert vector_store.deleted_document_ids == []


def test_delete_document_returns_unavailable_without_container() -> None:
    """Document deletion must fail safely when the container is absent."""

    client = TestClient(create_test_app())

    response = client.delete("/v1/documents/document-123")

    assert response.status_code == 503
    assert (
        response.json()["detail"]["code"]
        == "vector_store_service_unavailable"
    )


def test_delete_document_returns_unavailable_for_invalid_container_service() -> None:
    """A container without a valid vector-store service is unavailable."""

    app = create_test_app()
    app.state.container = SimpleNamespace(
        vector_store_service=object(),
    )

    response = TestClient(app).delete(
        "/v1/documents/document-123",
    )

    assert response.status_code == 503
    assert (
        response.json()["detail"]["code"]
        == "vector_store_service_unavailable"
    )


def test_delete_document_sanitizes_storage_operational_failure() -> None:
    """Storage diagnostics must not leak through the deletion endpoint."""

    service = build_vector_store_service(FailingVectorStore())
    client = TestClient(
        create_test_app(vector_store_service=service),
    )

    response = client.delete("/v1/documents/document-123")

    assert response.status_code == 503
    assert (
        response.json()["detail"]["code"]
        == "document_deletion_unavailable"
    )
    assert (
        response.json()["detail"]["message"]
        == (
            "The document could not be deleted because storage "
            "is temporarily unavailable."
        )
    )
    assert "Internal database connection details" not in response.text


def test_vector_store_service_dependency_resolves_container_service() -> None:
    """The dependency must return the service owned by the container."""

    service = build_vector_store_service()
    app = create_test_app(vector_store_service=service)

    def read_vector_store_service(
        resolved_service: VectorStoreService = (
            _vector_store_service_test_dependency
        ),
    ) -> dict[str, bool]:
        """Expose dependency resolution without invoking storage."""

        return {"resolved": resolved_service is service}

    app.add_api_route(
        "/test/vector-store-service",
        read_vector_store_service,
        methods=["GET"],
    )

    response = TestClient(app).get("/test/vector-store-service")

    assert response.status_code == 200
    assert response.json() == {"resolved": True}
