# PlugRAG

### A Modular, Local-First Retrieval-Augmented Generation Platform

PlugRAG is a modular Retrieval-Augmented Generation (RAG) platform designed around explicit architectural boundaries, replaceable infrastructure adapters, and independently testable application services.

It provides a complete local-first RAG execution path:

- Document loading and ingestion
- Text chunking and embedding
- Persistent vector indexing and retrieval
- Evidence selection and token-aware context assembly
- Prompt construction
- LLM-based answer generation
- HTTP-based RAG serving
- Retrieval evaluation, persistence, and benchmark comparison

The project follows a **modular monolith architecture** informed by Clean Architecture and dependency inversion. Its objective is to provide a maintainable foundation for experimenting with, evaluating, and eventually deploying production-grade RAG systems.

PlugRAG is an actively developed engineering project. Its implemented capabilities are distinguished from planned production infrastructure throughout this document.

---

## 1. Project Vision

The objective of PlugRAG is to build a RAG platform whose internal components can evolve independently without creating unnecessary coupling between business logic and infrastructure.

Rather than treating RAG as a single chain of library calls, PlugRAG models it as a collection of cooperating application services with explicit contracts.

The platform is designed around five architectural goals:

1. **Modularity:** Separate ingestion, retrieval, context assembly, prompt construction, generation, and evaluation.
2. **Dependency inversion:** Application services depend on domain-owned interfaces rather than concrete infrastructure implementations.
3. **Testability:** Core application behaviour can be tested independently of external providers and persistent infrastructure.
4. **Provenance:** Retrieved evidence retains document and source information throughout execution.
5. **Operational control:** Model selection, storage configuration, retrieval limits, and context budgets are deployment concerns rather than arbitrary client-controlled settings.

The long-term vision is to evolve this foundation into a reliable, observable, deployable RAG service with stronger operational guarantees.

---

## 2. Engineering Objectives

PlugRAG is developed with the following engineering objectives.

| Objective | Engineering approach |
|---|---|
| Architectural independence | Domain-owned interfaces and dependency inversion |
| Replaceable infrastructure | Adapters for embeddings, generation, document loading, and vector storage |
| Controlled ingestion | Explicit ingestion, chunking, embedding, and indexing stages |
| Grounded generation | Evidence-aware prompt construction and context assembly |
| Context efficiency | Token-aware evidence selection with a configurable budget |
| Persistent retrieval | Qdrant-backed vector storage |
| Reproducible evaluation | Persisted evaluation runs and benchmark comparisons |
| HTTP serving | FastAPI application factory and dependency injection |
| Configuration safety | Centralized immutable settings with validation |
| Testability | Unit and integration tests with isolated application contracts |

The architecture favours explicit behaviour over hidden framework conventions.

---

## 3. Architecture Overview

PlugRAG is implemented as a modular monolith.

Its modules are deployed as one application, but their responsibilities are separated through defined interfaces and dependency boundaries.

### High-level architecture

```mermaid
flowchart TB
    Client["HTTP Client"]

    subgraph API["HTTP Boundary"]
        Router["FastAPI Router"]
        Schemas["Request / Response Schemas"]
        Mappers["API Mappers"]
    end

    subgraph Bootstrap["Bootstrap and Composition Root"]
        App["Application Factory"]
        Container["Dependency Container"]
        Settings["Validated Settings"]
    end

    subgraph Application["Application Layer"]
        Retrieval["Retrieval Service"]
        Context["Context Assembly"]
        Prompt["Prompt Construction"]
        Orchestration["RAG Orchestration"]
        Generation["Generation"]
        Evaluation["Evaluation"]
    end

    subgraph Domain["Domain Layer"]
        Models["Domain Models"]
        Interfaces["Domain Interfaces"]
        Exceptions["Domain Exceptions"]
    end

    subgraph Infrastructure["Infrastructure Layer"]
        Embedder["Sentence Transformers"]
        Tokenizer["Hugging Face Tokenizer"]
        VectorStore["Qdrant"]
        LLM["Ollama"]
        Loaders["Document Loaders"]
        EvaluationRepo["JSON Evaluation Repository"]
    end

    Client --> Router
    Router --> Schemas
    Router --> Mappers
    Router --> Orchestration

    App --> Container
    Settings --> Container
    Container --> Retrieval
    Container --> Context
    Container --> Prompt
    Container --> Orchestration

    Orchestration --> Retrieval
    Orchestration --> Context
    Orchestration --> Prompt
    Orchestration --> Generation

    Retrieval --> Interfaces
    Context --> Interfaces
    Generation --> Interfaces
    Evaluation --> Interfaces

    Interfaces --> Embedder
    Interfaces --> Tokenizer
    Interfaces --> VectorStore
    Interfaces --> LLM
    Interfaces --> Loaders
    Interfaces --> EvaluationRepo

    Models --> Application
    Models --> Infrastructure
```

The diagram represents the architectural relationships, not a claim that every component is dynamically interchangeable at runtime.

The current production composition explicitly constructs:

- `SentenceTransformerEmbedder`
- `HuggingFaceTokenCounter`
- `OllamaGenerationProvider`
- `QdrantVectorStore`
- `JsonEvaluationRepository` for evaluation persistence when configured through the evaluation workflow

The first four are assembled through the application composition root. Other infrastructure adapters remain independently available to their respective application workflows.

---

## 4. Architectural Layers

### 4.1 Domain Layer

The domain layer defines the core concepts and contracts used throughout PlugRAG.

It contains no dependency on FastAPI, Ollama, Qdrant, or other external frameworks.

Important domain models include:

- `Document`
- `Chunk`
- `EmbeddedChunk`
- `VectorSearchFilter`
- `VectorSearchResult`
- `GenerationRequest`
- `GenerationResponse`
- `RetrievedEvidence`
- `EvaluationCase`
- `EvaluationDataset`

Domain-owned interfaces include:

- `DocumentLoader`
- `TextEmbedder`
- `VectorStore`
- `GenerationProvider`

The domain also contains operational exceptions used to represent failures at architectural boundaries.

### 4.2 Application Layer

The application layer implements the platform's use cases.

It coordinates domain contracts and infrastructure-independent workflows.

Its main responsibilities include:

**Chunking**
- Character-based chunking
- Batch chunking
- Chunking results

**Context assembly**
- Evidence selection
- Token-budget enforcement
- Context accounting
- Excluded-evidence tracking

**Embedding**
- Batch embedding orchestration
- Embedding result management

**Ingestion**
- Loader registry
- File discovery
- Duplicate detection
- Batch ingestion

**Pipelines**
- Ingestion-to-chunking pipeline
- Ingestion-to-chunking-to-embedding pipeline

**Retrieval**
- Vector-store application service
- Query embedding and retrieval coordination

**Prompt construction**
- Prompt templates
- Prompt rendering
- Prompt construction service

**Generation and orchestration**
- RAG orchestration requests
- RAG execution results
- Execution status and failure-stage tracking
- Coordination of retrieval, context assembly, prompt construction, and generation

**Evaluation**
- Evaluation datasets and cases
- Retrieval metrics
- Evaluation execution
- Evaluation persistence contracts
- Benchmark comparison

Application services receive their dependencies through constructor injection.

They do not instantiate production infrastructure adapters themselves.

### 4.3 Infrastructure Layer

The infrastructure layer provides concrete implementations of domain-owned interfaces.

Current implementations include:

| Responsibility | Implementation |
|---|---|
| Text embeddings | Sentence Transformers |
| LLM generation | Ollama |
| Token counting | Hugging Face tokenizer |
| Persistent vector storage | Qdrant |
| In-memory vector storage | InMemoryVectorStore |
| Evaluation persistence | JSON evaluation repository |
| Document loading | Format-specific document loaders |

The document loader implementations cover:

- TXT
- Markdown
- HTML
- XML
- RTF
- PDF
- DOCX
- PPTX
- XLSX
- JSON
- JSONL
- CSV
- YAML

Infrastructure-specific behaviour remains outside the domain and application layers.

### 4.4 API Layer

The API layer exposes application functionality through HTTP.

It contains:

- FastAPI routes
- Request schemas
- Response schemas
- Request and response mappers
- Dependency resolution

The router does not construct infrastructure adapters, load models, open vector databases, or read provider-specific configuration.

The API translates validated external requests into application requests and converts application results into public response DTOs.

### 4.5 Bootstrap Layer

The bootstrap layer is the composition root.

Its responsibilities include:

- Resolving application settings
- Constructing infrastructure adapters
- Validating embedding/vector dimension compatibility
- Wiring application services
- Managing resource ownership
- Handling partial startup cleanup
- Defining default application prompts

The application factory controls the lifetime of the dependency container.

This keeps infrastructure construction out of HTTP routes and application services.

---

## 5. End-to-End Data Flow

PlugRAG has two principal workflows: ingestion and RAG execution.

### 5.1 Ingestion workflow

```mermaid
flowchart TD
    A["Source Documents"] --> B["File Discovery"]
    B --> C["Document Loader Registry"]
    C --> D["Document Objects"]
    D --> E["Duplicate Detection"]
    E --> F["Text Chunking"]
    F --> G["Chunk Objects"]
    G --> H["Embedding Service"]
    H --> I["Embedded Chunks"]
    I --> J["Vector Store"]
    J --> K["Indexed Documents"]
```

The ingestion workflow separates document discovery, format-specific loading, duplicate detection, chunking, embedding, and indexing.

### 5.2 RAG execution workflow

```mermaid
flowchart TD
    A["User Query"] --> B["Query Embedding"]
    B --> C["Vector Retrieval"]
    C --> D["Retrieved Evidence"]
    D --> E["Context Assembly"]
    E --> F{"Evidence Selected?"}
    F -->|No| G["No Evidence Result"]
    F -->|Yes| H["Prompt Construction"]
    H --> I["LLM Generation"]
    I --> J["RAG Result"]
    J --> K["HTTP Response"]
```

The RAG orchestration service coordinates the application workflow.

It does not directly own the infrastructure implementations used by its collaborators.

### 5.3 Context assembly

Context assembly is a separate application responsibility.

It applies a configured token budget to retrieved evidence and tracks:

- Total retrieved evidence
- Selected evidence
- Excluded evidence
- Token count
- Maximum token budget
- Token counter identity
- Whether token accounting is exact or estimated

Evidence excluded because it exceeds the context budget is represented separately from selected evidence.

This preserves useful retrieval provenance without pretending that every retrieved item was included in the generated prompt.

### 5.4 Generation

The generation stage receives a constructed prompt through the `GenerationProvider` contract.

The current production adapter uses Ollama.

Generation outcomes distinguish completed, incomplete, and failed operations.

The orchestration result also preserves the stage at which a failure occurred.

---

## 6. Core Capabilities

### Implemented capabilities

| Capability | Status |
|---|---|
| Document loading | Implemented |
| Multi-format document support | Implemented |
| File discovery | Implemented |
| Duplicate detection | Implemented |
| Character-based chunking | Implemented |
| Batch chunking | Implemented |
| Batch embedding | Implemented |
| In-memory vector storage | Implemented |
| Persistent Qdrant storage | Implemented |
| Similarity-based retrieval | Implemented |
| Source and document filtering | Implemented |
| Top-level metadata filtering | Implemented |
| Token-aware context assembly | Implemented |
| Prompt templates and rendering | Implemented |
| Ollama generation integration | Implemented |
| End-to-end RAG orchestration | Implemented |
| FastAPI HTTP serving | Implemented |
| Centralized validated configuration | Implemented |
| Retrieval evaluation | Implemented |
| Evaluation run persistence | Implemented |
| Benchmark comparison | Implemented |

### Important boundaries

The following should not be confused with implemented functionality:

- A complete browser-based user interface
- Multi-user authentication and authorization
- Conversation history or persistent conversational memory
- Multi-tenant data isolation
- Production monitoring and distributed tracing
- Container-based deployment
- Automated backup and disaster recovery
- A comprehensive deployment and operations platform

These remain future engineering work.

---

## 7. Retrieval Architecture

PlugRAG uses embedding-based vector retrieval.

A query is embedded using the configured embedding model and compared against indexed document chunks.

The retrieval service coordinates query embedding and vector-store operations.

### 7.1 Embedding model

The current default embedding model is:

`BAAI/bge-small-en-v1.5`

Its configured embedding dimension is 384.

The application composition root checks the actual model dimension against the configured vector dimension before constructing the persistent vector store.

This prevents an incompatible embedding configuration from silently being used with an existing vector collection.

### 7.2 Similarity retrieval

The vector-store implementations support similarity-based retrieval.

The current architecture includes:

- `InMemoryVectorStore`
- `QdrantVectorStore`

The in-memory implementation supports isolated testing and non-persistent workflows.

Qdrant provides persistent local vector storage.

### 7.3 Retrieval filters

Retrieval supports:

- Source filtering
- Document ID filtering
- Top-level metadata filtering

Metadata filters support scalar values.

Multiple filter conditions are combined using AND semantics.

Nested metadata paths are not supported by the current public filter contract.

### 7.4 Retrieval limit

The deployment configuration provides the default retrieval limit.

The HTTP request may override this with a positive `retrieval_limit`.

If the client omits the field or explicitly supplies `null`, the configured default is used.

This keeps deployment policy separate from client-controlled request parameters.

---

## 8. Vector Storage Strategy

PlugRAG separates vector storage from application-level retrieval.

The `VectorStore` domain interface defines the storage contract.

Concrete implementations provide the underlying storage behaviour.

### In-memory storage

`InMemoryVectorStore` is useful for:

- Unit testing
- Isolated workflows
- Fast experimentation
- Testing application services without persistent infrastructure

It is not a substitute for durable production storage.

### Qdrant storage

`QdrantVectorStore` provides persistent local vector storage.

The current composition root configures it using:

- Embedding dimension
- Embedding model identity
- Persistence directory
- Collection name

The container owns the Qdrant resource and closes it during application shutdown.

If startup fails after Qdrant initialization but before the dependency graph is successfully constructed, the composition root attempts to close the partially initialized resource before propagating the original error.

This provides an explicit resource ownership and cleanup boundary.

---

## 9. Key Engineering Decisions

### 9.1 Modular monolith

PlugRAG uses a modular monolith rather than beginning with distributed microservices.

This reduces deployment and operational complexity while preserving internal architectural boundaries.

### 9.2 Domain-owned interfaces

Infrastructure implementations depend on contracts defined by the domain.

This allows application workflows to remain independent of concrete providers.

### 9.3 Explicit composition root

Production dependencies are constructed in the bootstrap layer.

HTTP routes and application services do not instantiate infrastructure adapters.

### 9.4 Constructor injection

Application services receive collaborators explicitly.

This makes dependencies visible, supports deterministic testing, and reduces hidden coupling.

### 9.5 Batch-oriented ingestion

Ingestion and embedding workflows support batch operations rather than requiring every document to be processed through unrelated standalone calls.

### 9.6 Evidence provenance

Retrieved evidence retains source and document identifiers, chunk information, offsets, and retrieval position.

The public API exposes this information through explicit evidence response models.

### 9.7 Token-aware context assembly

The context assembly service enforces a configurable context budget and reports its accounting information.

The API distinguishes exact token measurements from estimates.

### 9.8 Versioned prompts

Default prompts are defined in the bootstrap layer.

The grounded question-answering prompt has an explicit template ID and version.

This makes prompt changes easier to identify when interpreting execution and evaluation results.

### 9.9 Immutable configuration

Application settings are centralized in a validated immutable settings object.

Configuration is resolved from the process environment rather than being scattered across infrastructure constructors.

### 9.10 Explicit failure semantics

RAG execution tracks operational failure stages.

The public API exposes sanitized failure information instead of leaking raw provider exceptions or internal diagnostics.

### 9.11 Evaluation persistence

Evaluation execution and persistence are separate responsibilities.

The application owns the evaluation repository contract, while infrastructure provides JSON persistence.

---

## 10. Project Structure

The following tree reflects the current implementation at the architectural-module level. It intentionally omits generated files, bytecode caches, virtual environments, and individual test modules.

```text
plugrag/
│
├── src/
│   └── plugrag/
│       │
│       ├── api/
│       │   ├── dependencies.py
│       │   ├── mappers.py
│       │   ├── response_mappers.py
│       │   ├── response_schemas.py
│       │   ├── router.py
│       │   └── schemas.py
│       │
│       ├── application/
│       │   ├── chunking/
│       │   ├── context/
│       │   ├── embeddings/
│       │   ├── evaluation/
│       │   ├── generation/
│       │   ├── ingestion/
│       │   ├── pipeline/
│       │   ├── prompts/
│       │   └── retrieval/
│       │
│       ├── bootstrap/
│       │   ├── app.py
│       │   ├── container.py
│       │   └── default_prompts.py
│       │
│       ├── config/
│       │   └── settings.py
│       │
│       ├── domain/
│       │   ├── exceptions/
│       │   ├── interfaces/
│       │   └── models/
│       │
│       ├── infrastructure/
│       │   ├── embeddings/
│       │   ├── evaluation/
│       │   ├── llms/
│       │   ├── loaders/
│       │   ├── tokenizers/
│       │   └── vectorstores/
│       │
│       └── observability/
│
├── tests/
│   ├── contract/
│   ├── e2e/
│   ├── integration/
│   ├── unit/
│   └── README.md
│
├── scripts/
│   ├── demo_batch_ingestion.py
│   ├── demo_rag_pipeline.py
│   └── run_signed_threshold_experiment.py
│
├── docs/
│   ├── adr/
│   ├── architecture/
│   ├── learning/
│   └── operations/
│
├── data/
├── experiments/
├── ui/
│
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

The `observability` and `ui` directories are currently placeholders, not completed implementations.

The contract and end-to-end test directories are also placeholders at this stage.

---

## 11. Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.11+ |
| HTTP framework | FastAPI |
| ASGI server | Uvicorn |
| Data validation | Pydantic |
| Embeddings | Sentence Transformers |
| Default embedding model | BAAI/bge-small-en-v1.5 |
| Tokenization | Hugging Face Transformers |
| Default tokenizer | Qwen/Qwen2.5-0.5B |
| LLM runtime | Ollama |
| Default generation model | qwen2.5:0.5b |
| Vector database | Qdrant |
| Evaluation persistence | JSON |
| Testing | pytest |
| Linting | Ruff |
| HTTP testing | HTTPX |

The project uses optional dependency groups to separate API, development, embedding, tokenizer, document-processing, and vector-storage dependencies.

---

## 12. Installation and Setup

### 12.1 Requirements

- Python 3.11 or newer
- Git
- An Ollama installation
- Sufficient memory and storage for the selected embedding and generation models
- Network access when downloading model files for the first time, unless those files are already available locally

### 12.2 Clone the repository

```bash
git clone https://github.com/Ayman-muhammad/plugrag.git
cd plugrag
```

### 12.3 Create a virtual environment

Windows Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 12.4 Install dependencies

For development and the complete currently implemented runtime stack:

```bash
pip install -e ".[api,dev,embeddings,huggingface-tokenizer,documents,qdrant]"
```

For runtime dependencies without the development tools:

```bash
pip install -e ".[api,embeddings,huggingface-tokenizer,documents,qdrant]"
```

### 12.5 Configure Ollama

Install and start Ollama separately.

Pull the default generation model:

```bash
ollama pull qwen2.5:0.5b
```

Verify that Ollama is responding:

```bash
ollama list
```

The default service address is:

```text
http://localhost:11434
```

### 12.6 Configure environment variables

The repository provides `.env.example` as a reference configuration template.

Copy it as a starting point:

```bash
cp .env.example .env
```

**Important:** `Settings.from_env()` reads values from the process environment. The application does not automatically parse `.env` files.

Consequently, copying `.env.example` to `.env` is not, by itself, sufficient to inject those values into the application.

Use your shell, deployment tooling, or an explicitly configured environment-file loader to make the variables available to the process.

### 12.7 Environment configuration

The current configuration reference is:

| Variable | Default | Purpose |
|---|---|---|
| `APP_ENV` | `development` | Application environment |
| `APP_NAME` | `PlugRAG` | Application name |
| `LOG_LEVEL` | `INFO` | Logging level configuration |
| `LLM_PROVIDER` | `ollama` | Supported generation provider identifier |
| `LLM_MODEL` | `qwen2.5:0.5b` | Generation model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | Provider timeout |
| `EMBEDDING_PROVIDER` | `huggingface` | Supported embedding provider identifier |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Embedding model |
| `EMBEDDING_DIMENSIONS` | `384` | Expected vector dimension |
| `EMBEDDING_DEVICE` | Empty | Optional embedding device |
| `VECTOR_STORE_PROVIDER` | `qdrant` | Supported vector-store provider identifier |
| `QDRANT_PERSIST_DIRECTORY` | `./data/qdrant` | Persistent Qdrant directory |
| `QDRANT_COLLECTION_NAME` | `plugrag_chunks` | Qdrant collection |
| `CHUNK_SIZE` | `500` | Chunk size |
| `CHUNK_OVERLAP` | `100` | Chunk overlap |
| `RETRIEVAL_TOP_K` | `5` | Default retrieval limit |
| `CONTEXT_MAX_TOKENS` | `4096` | Context assembly token budget |
| `TOKENIZER_MODEL` | `Qwen/Qwen2.5-0.5B` | Tokenizer model |
| `TOKENIZER_REVISION` | Empty | Optional tokenizer revision |
| `TOKENIZER_LOCAL_FILES_ONLY` | `true` | Restrict tokenizer loading to local files |

The settings implementation validates supported environment values and configuration invariants.

For example, chunk overlap must remain smaller than chunk size.

The current production composition uses the concrete Ollama, Sentence Transformers, Hugging Face tokenizer, and Qdrant implementations. The provider identifiers do not imply that arbitrary alternative providers can already be selected dynamically.

### 12.8 Tokenizer availability

The tokenizer is configured with an explicit local-files-only policy.

When `TOKENIZER_LOCAL_FILES_ONLY=true`, the configured tokenizer must already be available locally.

If it is not available, application initialization fails rather than silently downloading model files.

For reproducible deployments, configure a specific immutable tokenizer revision.

### 12.9 Run the API

Start the FastAPI application using its factory:

```bash
uvicorn plugrag.bootstrap.app:create_app --factory --host 127.0.0.1 --port 8000
```

The application constructs its dependency container during startup.

Startup can fail if required models, tokenizer files, vector storage, or other infrastructure cannot be initialized.

The current API process should therefore be started only after its runtime dependencies have been prepared.

---

## 13. Running the Demonstrations

PlugRAG includes demonstration scripts for the implemented ingestion and RAG workflows.

### Batch ingestion demonstration

```bash
python scripts/demo_batch_ingestion.py
```

This demonstrates the batch ingestion workflow.

### RAG pipeline demonstration

```bash
python scripts/demo_rag_pipeline.py
```

This demonstrates the retrieval-augmented generation workflow.

### Signed threshold experiment

```bash
python scripts/run_signed_threshold_experiment.py
```

This runs the signed-threshold experiment.

The scripts are development and demonstration entry points. They should not be treated as production deployment commands.

---

## 14. Testing and Quality Assurance

PlugRAG uses pytest for automated testing and Ruff for linting.

The test suite is organized by testing responsibility:

```text
tests/
├── unit/
├── integration/
├── contract/
└── e2e/
```

### Unit tests

Unit tests validate individual components and application behaviour.

Coverage includes areas such as:

- API request and response contracts
- Settings validation
- Application factory
- Dependency container
- Context assembly
- Prompt construction
- Generation behaviour
- Ollama provider behaviour
- Retrieval
- Evaluation metrics
- Evaluation persistence
- Benchmark comparison

### Integration tests

Integration tests verify interactions between application components.

The current integration suite includes ingestion-to-chunking and RAG pipeline workflows.

### Contract and end-to-end testing

The contract and end-to-end test directories are currently placeholders.

Their presence in the directory structure does not mean comprehensive contract or deployed-service end-to-end coverage has been completed.

### Retrieval evaluation

The evaluation implementation currently includes:

- Precision@K
- Recall@K
- Reciprocal Rank@K
- Per-case retrieval latency
- Dataset-level metric aggregation
- Per-case failure isolation
- Evaluation run persistence
- Benchmark comparison

These are retrieval evaluation metrics. They should not be interpreted as a complete evaluation of generated answer correctness, faithfulness, or user satisfaction.

### Quality checks

Run the complete test suite:

```bash
pytest -q
```

Run Ruff:

```bash
ruff check .
```

Check formatting consistency:

```bash
ruff format --check .
```

Check Python compilation:

```bash
python -m compileall -q src tests scripts
```

Review whitespace and patch integrity:

```bash
git diff --check
```

The current development baseline following the configurable FastAPI serving milestone is:

- **1,577 tests passed**
- Ruff checks passed
- Python compilation passed
- Staged diff integrity checks passed

This is a historical validation baseline for the committed implementation, not a guarantee that every future checkout or environment will reproduce the same result.

---

## 15. Design Principles

PlugRAG follows several engineering principles.

### Separation of concerns

Each architectural layer has a clearly defined responsibility.

The API handles HTTP. Application services coordinate use cases. The domain defines contracts and models. Infrastructure implements external integrations.

### Dependency inversion

High-level application workflows depend on abstractions rather than concrete infrastructure classes.

### Explicit lifecycle management

Resources with explicit cleanup contracts are owned by the composition root and released through the application lifecycle.

### Fail-fast configuration

Invalid configuration and incompatible infrastructure should be detected during initialization rather than producing unpredictable downstream behaviour.

### Evidence preservation

Evidence provenance should remain traceable from retrieval through context assembly and the public API response.

### Bounded context construction

The context assembly service applies a token budget and accounts for selected and excluded evidence.

### Stable external contracts

Public HTTP schemas are separate from internal application and domain models.

This allows the HTTP contract to evolve without exposing internal implementation details.

### Controlled error disclosure

The API exposes sanitized operational failure information rather than raw exception messages or internal provider diagnostics.

### Testability by construction

Dependencies are injected explicitly so that application workflows can be exercised independently of production infrastructure.

---

## 16. Current Implementation Status

The following table describes the current engineering state.

| Area | Status | Notes |
|---|---|---|
| Domain models and interfaces | Implemented | Core contracts and models |
| Document ingestion | Implemented | Multi-format loader registry |
| Chunking | Implemented | Character and batch chunking |
| Embedding | Implemented | Sentence Transformers |
| Vector storage | Implemented | In-memory and Qdrant |
| Retrieval | Implemented | Similarity search and filters |
| Context assembly | Implemented | Token-budget enforcement |
| Prompt construction | Implemented | Versioned default prompt |
| LLM generation | Implemented | Ollama integration |
| RAG orchestration | Implemented | Multi-stage execution |
| HTTP API | Implemented | FastAPI application factory |
| Configuration | Implemented | Validated immutable settings |
| Evaluation | Implemented | Retrieval metrics and run persistence |
| Benchmark comparison | Implemented | Persisted evaluation comparison |
| UI | Not implemented | Placeholder directory only |
| Observability | Not implemented | Placeholder package only |
| Authentication | Not implemented | No production access-control layer |
| Containerization | Not implemented | No verified Docker deployment setup |
| Contract testing | Not implemented | Directory placeholder |
| End-to-end deployment testing | Not implemented | Directory placeholder |
| Production readiness | In progress | Requires operational hardening and verification |

### API endpoints

The current HTTP API exposes:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Report HTTP process health |
| `POST` | `/v1/rag/query` | Execute a RAG query |

Interactive API documentation is available through FastAPI's generated OpenAPI interface while the application is running.

### Health endpoint semantics

`GET /health` reports whether the HTTP application process is responding.

It returns:

```json
{
  "status": "healthy",
  "service": "plugrag-api"
}
```

It does not perform a dependency readiness check.

A successful response must not be interpreted as proof that Ollama, Qdrant, embedding models, or tokenizer resources are all operational.

### RAG request example

`POST /v1/rag/query`

```json
{
  "query": "What does the document say about the project architecture?",
  "retrieval_limit": 5,
  "filters": {
    "source": "architecture.md",
    "metadata": {
      "category": "engineering"
    }
  },
  "min_score": 0.5,
  "prompt_variables": {},
  "temperature": 0.2,
  "max_output_tokens": 512,
  "timeout_seconds": 60
}
```

All fields other than `query` are optional.

The request schema rejects unknown fields, invalid retrieval limits, blank queries, invalid prompt variable names, non-finite numeric values, and empty filter objects.

The public API deliberately excludes provider selection, model names, vector database paths, and infrastructure configuration.

### RAG response structure

A successful response exposes a structured result containing:

- Overall execution status
- Execution duration
- Generated answer
- Generation metadata
- Selected evidence
- Excluded evidence
- Context accounting
- Optional sanitized failure information

A simplified successful response has the following shape:

```json
{
  "status": "completed",
  "duration_ms": 1200.0,
  "answer": "The document describes a modular architecture.",
  "generation": {
    "status": "completed",
    "duration_ms": 850.0,
    "model_name": "qwen2.5:0.5b",
    "completion_status": "completed",
    "finish_reason": null,
    "usage": {
      "input_tokens": null,
      "output_tokens": null
    }
  },
  "evidence": [
    {
      "chunk_id": "chunk-001",
      "document_id": "doc-001",
      "source": "architecture.md",
      "content": "PlugRAG uses modular architecture.",
      "score": 0.87,
      "chunk_index": 0,
      "start_char": 0,
      "end_char": 34,
      "retrieval_position": 0,
      "metadata": {}
    }
  ],
  "excluded_evidence": [],
  "context": {
    "token_count": 250,
    "max_tokens": 4096,
    "counter_id": "example-token-counter",
    "is_exact": true,
    "retrieved_count": 1,
    "selected_count": 1,
    "excluded_count": 0
  },
  "failure": null
}
```

This is an illustrative example. It demonstrates a completed response with one selected evidence item and context accounting consistent with the evidence arrays. The token count and counter identifier are illustrative values, not measurements from a live execution.

The supported overall statuses are:

- `completed`
- `incomplete`
- `no_evidence`
- `failed`

Failure responses identify the stage at which the operation failed:

- `retrieval`
- `context_assembly`
- `prompt_construction`
- `generation`

Failure responses use a controlled public error message and do not expose raw internal exception diagnostics.

---

## 17. Roadmap

The next development phase focuses on production readiness.

### Phase 1 — Documentation and project audit

Objectives:

- Align documentation with the current implementation.
- Verify installation and configuration instructions.
- Document actual API contracts.
- Distinguish implemented functionality from planned functionality.
- Establish a verified project baseline.

### Phase 2 — Operational configuration

Objectives:

- Review environment-specific configuration.
- Define production configuration requirements.
- Validate model and storage compatibility.
- Establish predictable startup behaviour.
- Document secrets and environment management.

### Phase 3 — API readiness

Objectives:

- Distinguish process health from dependency readiness.
- Define readiness semantics.
- Establish appropriate timeout and request-size policies.
- Review API error handling and response stability.
- Introduce authentication and authorization before exposing the service to untrusted clients.

### Phase 4 — Containerization

Objectives:

- Create a reproducible application image.
- Define persistent storage handling.
- Document model and tokenizer provisioning.
- Define service networking.
- Establish container startup and shutdown behaviour.

### Phase 5 — Observability

Objectives:

- Implement structured logging.
- Add request and execution correlation.
- Record retrieval, context assembly, and generation timings.
- Track operational failures.
- Introduce metrics and tracing where appropriate.

### Phase 6 — Deployment and operational verification

Objectives:

- Define deployment architecture.
- Establish backup and recovery procedures.
- Validate persistent storage behaviour.
- Add contract and end-to-end tests.
- Verify restart and shutdown behaviour.
- Document incident diagnosis and operational procedures.

The roadmap is intentionally staged. Production readiness should be established through tested operational guarantees rather than the existence of configuration files or deployment scripts alone.

---

## 18. Limitations and Future Engineering Work

PlugRAG has a functioning RAG application and HTTP serving foundation, but it is not yet a fully hardened production platform.

### Infrastructure limitations

- The current production composition uses concrete Ollama, Sentence Transformers, Hugging Face tokenizer, and Qdrant adapters.
- The provider identifiers in configuration do not yet represent a general-purpose dynamic plugin registry.
- The default vector storage configuration uses local persistent Qdrant storage.
- Model and tokenizer availability must be prepared for the runtime environment.

### API limitations

- The health endpoint reports process health rather than dependency readiness.
- Authentication and authorization are not implemented.
- Multi-user and multi-tenant isolation are not implemented.
- Rate limiting and production traffic controls have not been established.
- The API has not yet been verified through a hardened production deployment.

### Observability limitations

- The observability package is currently a placeholder.
- Production-grade structured logging, metrics, tracing, and alerting are not yet implemented.

### Testing limitations

- Unit and integration tests exist.
- Contract and end-to-end test directories are placeholders.
- A complete deployed-service verification suite remains future work.

### Product limitations

- There is no implemented user interface.
- Persistent conversational history is not implemented.
- Retrieval evaluation does not yet constitute a complete LLM answer-quality evaluation framework.

### Operational limitations

- Containerization has not yet been implemented.
- Backup and disaster recovery procedures are not yet established.
- Production deployment and operational runbooks remain future work.

These limitations are explicit engineering work items, not capabilities that should be assumed from the current architecture.

---

## 19. Engineering Philosophy

PlugRAG is built around the principle that a reliable RAG platform requires more than connecting an embedding model to a vector database and an LLM.

A robust system needs explicit boundaries, predictable execution, controlled configuration, evidence provenance, meaningful evaluation, and operational discipline.

The project therefore prioritizes:

- Architectural clarity over unnecessary abstraction
- Explicit dependencies over hidden coupling
- Testable application services over tightly integrated pipelines
- Evidence-grounded generation over unsupported answers
- Measurable retrieval behaviour over anecdotal quality claims
- Controlled resource ownership over implicit lifecycle assumptions
- Verified production capabilities over premature production-readiness claims

The intended result is a maintainable RAG platform that can evolve from a local-first engineering system into a dependable production service without abandoning its architectural foundations.

---

**PlugRAG — Modular by design. Evidence-grounded by execution. Built for engineering discipline.**