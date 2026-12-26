# PlugRAG

### A Modular, Local-First Retrieval-Augmented Generation Platform

PlugRAG is a modular Retrieval-Augmented Generation (RAG) platform built around explicit architectural boundaries, replaceable infrastructure adapters, controlled model execution, and independently testable application services.

It implements an end-to-end RAG workflow covering:

- Multi-format document ingestion and duplicate detection.
- Text chunking and batch embedding.
- Persistent vector indexing and similarity retrieval.
- Evidence selection and token-budgeted context assembly.
- Versioned prompt construction and grounded answer generation.
- HTTP-based RAG execution through FastAPI.
- Retrieval evaluation, persisted evaluation runs, and benchmark comparison.
- Structured logging, request correlation, and optional OpenTelemetry instrumentation.
- Container deployment with explicit model provisioning and offline runtime verification.

PlugRAG follows a **modular monolith architecture** informed by Clean Architecture and dependency inversion. Application workflows depend on domain-owned contracts rather than concrete infrastructure implementations.

> **Project status:** PlugRAG has a functioning RAG application, a containerized local deployment, an explicit model-provisioning workflow, and a manually verified live API execution path. Production readiness remains in progress. Authentication, backup and recovery, production monitoring, and broader operational guarantees remain outstanding.

---

## Contents

1. [Project Overview](#1-project-overview)
2. [Engineering Principles](#2-engineering-principles)
3. [Architecture](#3-architecture)
4. [Execution Workflows](#4-execution-workflows)
5. [Core Capabilities](#5-core-capabilities)
6. [Retrieval and Context](#6-retrieval-and-context)
7. [Storage and Resource Ownership](#7-storage-and-resource-ownership)
8. [Model Provisioning and Runtime Integrity](#8-model-provisioning-and-runtime-integrity)
9. [Observability and Failure Handling](#9-observability-and-failure-handling)
10. [Project Structure](#10-project-structure)
11. [Technology Stack](#11-technology-stack)
12. [Installation and Local Development](#12-installation-and-local-development)
13. [Docker Deployment](#13-docker-deployment)
14. [HTTP API](#14-http-api)
15. [Evaluation and Testing](#15-evaluation-and-testing)
16. [Configuration Reference](#16-configuration-reference)
17. [Security and Operational Boundaries](#17-security-and-operational-boundaries)
18. [Implementation Status and Roadmap](#18-implementation-status-and-roadmap)
19. [Limitations](#19-limitations)

---

## 1. Project Overview

The objective of PlugRAG is to build a RAG platform whose internal components can evolve independently without creating unnecessary coupling between application behaviour and infrastructure.

A RAG system is more than an embedding model connected to a vector database and an LLM. Its reliability depends on the complete execution path:

- Document discovery and interpretation.
- Content segmentation and representation.
- Embedding generation and indexing.
- Evidence retrieval and selection.
- Context construction under a token budget.
- Prompt construction and generation.
- Failure representation and result handling.
- Configuration, deployment, observability, and testing.

PlugRAG treats these as explicit engineering responsibilities rather than hiding them inside a single framework pipeline.

### Design objectives

| Objective | Engineering approach |
|---|---|
| Architectural independence | Domain-owned interfaces and dependency inversion |
| Replaceable infrastructure | Concrete adapters behind explicit contracts |
| Controlled ingestion | Separate discovery, loading, chunking, embedding, and indexing |
| Grounded generation | Evidence-aware context and prompt construction |
| Context efficiency | Token-aware selection and explicit accounting |
| Persistent retrieval | Qdrant-backed vector storage |
| Reproducible execution | Provisioned model snapshots and immutable manifest revisions |
| Operational predictability | Validated settings and explicit lifecycle ownership |
| Observability | Structured logging, request correlation, and optional OpenTelemetry |
| Testability | Isolated unit and integration tests |

The long-term objective is to evolve this foundation into a dependable RAG service without sacrificing architectural clarity.

---

## 2. Engineering Principles

PlugRAG is guided by the following principles:

1. **Explicit boundaries:** HTTP handling, application orchestration, domain contracts, infrastructure integrations, and resource lifecycle management have distinct responsibilities.
2. **Dependency inversion:** Application services depend on abstractions owned by the domain. Infrastructure adapters implement those abstractions.
3. **Deterministic configuration:** Runtime behaviour is derived from validated configuration. Unsupported providers and invalid values fail explicitly.
4. **Reproducible model execution:** Model availability and identity are deployment concerns, separated from normal API startup.
5. **Evidence provenance:** Evidence retains source and document identity through retrieval, context assembly, and response construction.
6. **Explicit failure semantics:** Failures are represented at meaningful execution boundaries, with sanitized public errors.
7. **Resource ownership:** Resources with cleanup requirements have explicit owners and lifecycle boundaries.
8. **Verified maturity:** A feature is not considered production-ready merely because its implementation or configuration exists. Its behaviour must be tested and documented.

---

## 3. Architecture

PlugRAG is implemented as a **modular monolith**. Its modules are deployed as one application, while responsibilities are separated through domain contracts, application services, and infrastructure boundaries.

This avoids introducing distributed-system complexity before the application requires it.

### 3.1 High-level architecture

```mermaid
flowchart TB
    Client["HTTP Client"]

    subgraph API["HTTP Boundary"]
        Router["FastAPI Router"]
        Schemas["Request / Response Schemas"]
        Mappers["API Mappers"]
    end

    subgraph Bootstrap["Bootstrap and Composition Root"]
        App["Application Factory and Lifespan"]
        Container["Dependency Container"]
        Settings["Validated Runtime Settings"]
        Manifest["Model Manifest Resolution"]
    end

    subgraph Application["Application Layer"]
        Ingestion["Ingestion"]
        Retrieval["Retrieval"]
        Context["Context Assembly"]
        Prompt["Prompt Construction"]
        Generation["Generation"]
        Orchestration["RAG Orchestration"]
        Evaluation["Evaluation"]
    end

    subgraph Domain["Domain Layer"]
        Models["Domain Models"]
        Interfaces["Domain Interfaces"]
        Exceptions["Domain Exceptions"]
    end

    subgraph Infrastructure["Infrastructure Layer"]
        Loaders["Document Loaders"]
        Embedder["Sentence Transformers"]
        Tokenizer["Hugging Face Tokenizer"]
        VectorStore["Qdrant / In-Memory"]
        LLM["Ollama"]
        EvaluationRepo["JSON Evaluation Repository"]
    end

    subgraph Operations["Operational Capabilities"]
        Logging["Structured Logging"]
        Correlation["Request Correlation"]
        Telemetry["Optional OpenTelemetry"]
        Provisioning["Model Provisioning"]
    end

    Client --> Router
    Router --> Schemas
    Router --> Mappers
    Router --> Orchestration

    App --> Manifest
    App --> Container
    Settings --> Container

    Container --> Ingestion
    Container --> Retrieval
    Container --> Context
    Container --> Prompt
    Container --> Generation
    Container --> Orchestration
    Container --> Evaluation

    Orchestration --> Retrieval
    Orchestration --> Context
    Orchestration --> Prompt
    Orchestration --> Generation

    Ingestion --> Interfaces
    Retrieval --> Interfaces
    Context --> Interfaces
    Generation --> Interfaces
    Evaluation --> Interfaces

    Interfaces --> Loaders
    Interfaces --> Embedder
    Interfaces --> Tokenizer
    Interfaces --> VectorStore
    Interfaces --> LLM
    Interfaces --> EvaluationRepo

    Provisioning --> Manifest
    App --> Logging
    Router --> Correlation
    App --> Telemetry

    Models --> Application
    Models --> Infrastructure
```

The diagram describes architectural responsibilities and dependencies. It does not imply that every infrastructure provider can already be selected dynamically at runtime.

### 3.2 Runtime composition

The current API composition root constructs the primary runtime adapters:

- `SentenceTransformerEmbedder`
- `HuggingFaceTokenCounter`
- `OllamaGenerationProvider`
- `QdrantVectorStore`

It also owns application-service construction and resource lifecycle management.

Evaluation persistence is provided by the JSON evaluation repository. Other adapters, including in-memory storage and document loaders, are available to their respective application workflows.

### 3.3 Architectural layers

| Layer | Responsibility |
|---|---|
| Domain | Core models, interfaces, and domain exceptions |
| Application | Ingestion, retrieval, context assembly, generation, orchestration, and evaluation use cases |
| Infrastructure | External integrations and concrete implementations of domain contracts |
| API | HTTP routes, request/response schemas, and mapping |
| Bootstrap | Configuration resolution, dependency construction, model-manifest validation, and lifecycle ownership |

**Domain contracts** include:

- `DocumentLoader`
- `TextEmbedder`
- `VectorStore`
- `GenerationProvider`

Representative domain models include `Document`, `Chunk`, `EmbeddedChunk`, `GenerationRequest`, `GenerationResponse`, `RetrievedEvidence`, and evaluation models.

Application services receive dependencies through constructor injection. They do not construct production infrastructure adapters themselves.

The bootstrap layer resolves validated settings, applies verified model revisions, constructs adapters, checks embedding/vector dimension compatibility, wires services, and manages application startup and shutdown.

---

## 4. Execution Workflows

PlugRAG has two principal data workflows: document ingestion and RAG execution.

### 4.1 Document ingestion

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

The ingestion workflow separates:

1. Source discovery.
2. Format-specific document loading.
3. Duplicate detection.
4. Text segmentation.
5. Embedding generation.
6. Persistent indexing.

Supported document formats include TXT, Markdown, HTML, XML, RTF, PDF, DOCX, PPTX, XLSX, JSON, JSONL, CSV, and YAML.

### 4.2 RAG execution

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

The RAG orchestration service coordinates retrieval, context assembly, prompt construction, and generation. It does not directly own the infrastructure implementations used by its collaborators.

### 4.3 Execution outcomes

RAG execution distinguishes four overall outcomes:

| Status | Meaning |
|---|---|
| `completed` | Execution completed successfully |
| `incomplete` | Execution produced a partial or incomplete result |
| `no_evidence` | No usable evidence was available for generation |
| `failed` | Execution failed at an application stage |

Results preserve available execution artifacts and identify the stage associated with a failure.

Retrieved evidence and selected context are separate concepts. A chunk may be retrieved but excluded from the final prompt because it exceeds the available context budget. PlugRAG preserves this distinction rather than reporting every retrieved chunk as evidence used for generation.

---

## 5. Core Capabilities

| Capability | Status |
|---|---|
| Multi-format document loading and discovery | Implemented |
| Duplicate detection | Implemented |
| Character-based and batch chunking | Implemented |
| Batch embedding | Implemented |
| In-memory vector storage | Implemented |
| Persistent Qdrant storage | Implemented |
| Similarity retrieval and filtering | Implemented |
| Token-aware context assembly | Implemented |
| Prompt templates and rendering | Implemented |
| Ollama generation integration | Implemented |
| End-to-end RAG orchestration | Implemented |
| FastAPI HTTP serving | Implemented |
| Validated immutable settings | Implemented |
| Model provisioning and manifest validation | Implemented |
| Offline runtime model loading | Implemented |
| Retrieval evaluation and persistence | Implemented |
| Benchmark comparison | Implemented |
| Structured logging and request correlation | Implemented |
| Optional OpenTelemetry instrumentation | Implemented |
| Docker image and Compose deployment | Implemented |
| Browser-based user interface | Not implemented |
| Authentication and authorization | Not implemented |
| Multi-tenant isolation | Not implemented |
| Backup and disaster recovery | Not implemented |

---

## 6. Retrieval and Context

### 6.1 Embedding model

The default embedding model is:

`BAAI/bge-small-en-v1.5`

Its expected embedding dimension is **384**.

The composition root checks the actual embedding dimension against the configured vector dimension before constructing the persistent vector store. This prevents an incompatible embedding configuration from silently being used with a collection configured for a different dimension.

### 6.2 Retrieval

The retrieval service coordinates query embedding and vector-store operations.

Supported implementations:

- `InMemoryVectorStore`
- `QdrantVectorStore`

The in-memory implementation supports isolated testing and non-persistent workflows. Qdrant provides persistent local vector storage.

### 6.3 Filters and retrieval limits

Retrieval supports:

- Source filtering.
- Document ID filtering.
- Top-level metadata filtering.

Metadata filters support scalar values, and multiple filter conditions use AND semantics. Nested metadata paths are not supported by the current public filter contract.

The default retrieval limit is controlled by `RETRIEVAL_TOP_K`. An HTTP request can override it with a positive `retrieval_limit`. If omitted or explicitly set to `null`, the configured default is used.

### 6.4 Context assembly

Context assembly applies a configurable token budget to retrieved evidence.

It tracks:

- Total retrieved evidence.
- Selected evidence.
- Excluded evidence.
- Token count and maximum token budget.
- Token counter identity.
- Whether token accounting is exact or estimated.

The default context budget is **4,096 tokens**.

The default tokenizer is `Qwen/Qwen2.5-0.5B`.

---

## 7. Storage and Resource Ownership

PlugRAG separates application-level retrieval from concrete storage implementations through the `VectorStore` interface.

### 7.1 In-memory storage

`InMemoryVectorStore` is intended for:

- Unit testing.
- Isolated application workflows.
- Fast experimentation.
- Testing without persistent infrastructure.

It is not a substitute for durable storage.

### 7.2 Qdrant storage

`QdrantVectorStore` provides persistent local vector storage.

The runtime configuration includes the embedding dimension, embedding model identity, persistence directory, and collection name.

The default collection is:

`plugrag_chunks`

In Docker, Qdrant data is stored in the named volume `plugrag-qdrant`.

The application owns the Qdrant resource and closes it during shutdown. If startup fails after Qdrant initialization but before the dependency graph is fully constructed, the composition root attempts to close the partially initialized resource before propagating the original error.

### 7.3 Docker persistent volumes

| Volume | Mount point | Purpose |
|---|---|---|
| `plugrag-qdrant` | `/app/data/qdrant` | Persistent vector database |
| `plugrag-model-cache` | `/app/model-cache` | Provisioned model assets and manifest |

The model-provisioning service shares the model-cache volume with the API but does not mount the Qdrant volume.

---

## 8. Model Provisioning and Runtime Integrity

Model availability is treated as a deployment concern rather than an implicit side effect of API startup.

PlugRAG separates network-dependent model provisioning from normal application execution.

### 8.1 Default models

| Purpose | Model | Expected configuration |
|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` | 384 dimensions |
| Tokenization | `Qwen/Qwen2.5-0.5B` | Revision recorded in manifest |

### 8.2 Provisioning workflow

```mermaid
flowchart TD
    A["Start Model Provisioner"] --> B["Resolve Model Specifications"]
    B --> C["Download Model Snapshots"]
    C --> D["Load Embedding Model Offline"]
    D --> E["Verify Embedding Dimension"]
    E --> F["Load Tokenizer Offline"]
    F --> G["Verify Tokenizer Identity and Usability"]
    G --> H{"All Checks Passed?"}
    H -->|No| I["Fail Without Updating Manifest"]
    H -->|Yes| J["Write Manifest Atomically"]
    J --> K["Provisioning Complete"]
```

The provisioner:

1. Resolves configured model specifications.
2. Downloads the required model snapshots.
3. Loads the embedding model using offline settings.
4. Verifies embedding dimension and model loadability.
5. Loads the tokenizer using offline settings.
6. Verifies tokenizer identity and usability.
7. Persists the manifest only after successful verification.

A failed verification must not publish a new manifest representing an unverified model state.

### 8.3 Manifest authority

The manifest is stored at:

`$HF_HOME/plugrag-model-manifest.json`

The default Hugging Face cache root is:

`./data/model-cache`

The Docker deployment uses:

`/app/model-cache`

The manifest records model repository identities and immutable revisions.

At API startup, PlugRAG:

- Loads and validates the manifest schema.
- Validates configured model repository identities.
- Resolves manifest revisions.
- Requires immutable commit revisions in production.
- Forces local-only model loading.
- Configures runtime adapters with the verified revisions.

The manifest is authoritative for runtime model revisions. Settings do not silently override the provisioned model identity.

If the manifest is missing, invalid, or inconsistent with configured repositories, application startup fails closed.

### 8.4 Offline runtime

The Docker API service uses:

```text
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

Embedding and tokenizer loading are configured to use local files only.

The model-provisioning service deliberately enables network access:

```text
HF_HUB_OFFLINE=0
TRANSFORMERS_OFFLINE=0
```

This prevents normal API startup from unexpectedly downloading model files.

### 8.5 Provisioning verification

Local provisioning:

```bash
python -m plugrag.infrastructure.model_provisioning
```

Offline verification without downloading:

```bash
python -m plugrag.infrastructure.model_provisioning --check
```

The check validates that provisioned snapshots and offline runtime-loading requirements are satisfied.

---

## 9. Observability and Failure Handling

Observability is implemented as an application capability rather than a dependency that application services must always initialize.

### 9.1 Structured logging and request correlation

PlugRAG uses structured application logging scoped to the application logger rather than unnecessarily modifying root logging configuration.

HTTP requests support correlation through `X-Request-ID`. Request-scoped context allows logs produced during execution to be associated with the originating request.

### 9.2 OpenTelemetry

Telemetry is disabled by default.

Enable it with:

```text
OBSERVABILITY_ENABLED=true
```

The OTLP HTTP endpoint is configured through:

```text
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
```

The implementation includes RAG execution and stage instrumentation, including spans and metrics. A no-op telemetry implementation is used when telemetry is disabled.

Telemetry failures are designed not to turn an otherwise valid RAG execution into a failed application operation.

Instrumentation avoids recording prompts, document content, retrieved evidence, generated answers, and raw exception messages. Outcome labels use bounded values rather than arbitrary user-controlled strings.

An external telemetry collector is not required when observability is disabled. Collector deployment, dashboards, and alerting remain deployment responsibilities.

### 9.3 Failure stages

RAG failures can be associated with these application stages:

- `retrieval`
- `context_assembly`
- `prompt_construction`
- `generation`

The public API exposes sanitized failure information rather than raw provider exceptions or internal infrastructure diagnostics.

---

## 10. Project Structure

The following tree describes the main architectural modules. It omits generated files, bytecode caches, virtual environments, and individual test modules.

```text
plugrag/
│
├── src/
│   └── plugrag/
│       ├── api/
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
│       │   ├── model_provisioning/
│       │   ├── tokenizers/
│       │   └── vectorstores/
│       │
│       └── observability/
│           ├── noop_telemetry.py
│           ├── telemetry.py
│           └── opentelemetry/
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
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── compose.yaml
├── pyproject.toml
├── uv.lock
└── README.md
```

The `contract` and `e2e` directories are organizational boundaries; comprehensive automated contract-testing and deployed-service end-to-end suites remain future work.

The `ui` directory is not an implemented browser application. Generated model-cache and local persistent-data files are excluded from the repository.

---

## 11. Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.11+ |
| HTTP framework | FastAPI |
| ASGI server | Uvicorn |
| Data validation | Pydantic |
| Embeddings | Sentence Transformers |
| Default embedding model | `BAAI/bge-small-en-v1.5` |
| Tokenization | Hugging Face Transformers |
| Default tokenizer | `Qwen/Qwen2.5-0.5B` |
| LLM runtime | Ollama |
| Default generation model | `qwen2.5:0.5b` |
| Vector database | Qdrant |
| Evaluation persistence | JSON |
| Telemetry | OpenTelemetry |
| Telemetry transport | OTLP HTTP |
| Containerization | Docker |
| Local orchestration | Docker Compose |
| Dependency installation | pip and uv |
| Dependency lockfile | `uv.lock` |
| Testing | pytest |
| Linting and formatting | Ruff |
| HTTP testing | HTTPX |

The project uses optional dependency groups to separate API, development, embedding, tokenizer, document-processing, vector-storage, and observability dependencies.

The Docker image installs the locked production dependency set.

---

## 12. Installation and Local Development

### 12.1 Requirements

- Python 3.11 or newer.
- Git.
- Ollama.
- Sufficient memory and storage for the selected models.
- Network access for first-time model provisioning.
- Docker Engine and Docker Compose for container deployment.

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

Development installation using pip:

```bash
pip install -e ".[api,dev,embeddings,huggingface-tokenizer,documents,qdrant,observability]"
```

Runtime installation without development tools:

```bash
pip install -e ".[api,embeddings,huggingface-tokenizer,documents,qdrant,observability]"
```

The repository also includes `uv.lock` for reproducible dependency resolution with uv.

### 12.5 Configure Ollama

Install and start Ollama separately.

Pull the default generation model:

```bash
ollama pull qwen2.5:0.5b
```

Verify availability:

```bash
ollama list
```

Default local endpoint:

```text
http://localhost:11434
```

### 12.6 Configure the environment

Copy the example configuration:

```bash
cp .env.example .env
```

`Settings.from_env()` reads from the process environment. It does not automatically parse `.env` files.

For local Python execution in Git Bash, load the values into the shell:

```bash
set -a
source .env
set +a
```

Docker Compose uses `env_file: .env` to inject configuration into its services.

### 12.7 Provision and verify models

Provision the required models:

```bash
python -m plugrag.infrastructure.model_provisioning
```

Verify the provisioned state without downloading:

```bash
python -m plugrag.infrastructure.model_provisioning --check
```

The API runtime uses the provisioned manifest to resolve model revisions and enforce local-only loading.

### 12.8 Start the API

After provisioning succeeds:

```bash
uvicorn plugrag.bootstrap.app:create_app --factory --host 127.0.0.1 --port 8000
```

The application constructs its dependency container during startup. Startup fails closed if the required model manifest is missing or invalid, model revisions cannot be resolved, or required infrastructure cannot be initialized.

API base URL:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## 13. Docker Deployment

PlugRAG includes a Docker image and Docker Compose deployment that separates the API runtime from model provisioning.

### 13.1 Services

| Service | Responsibility |
|---|---|
| `api` | Runs the FastAPI application and local Qdrant runtime |
| `model-provisioner` | Downloads and verifies model assets before API startup |

The model-provisioning service is available through the `provision` Compose profile. Provisioning is an explicit deployment step, not an automatic API startup dependency.

### 13.2 Prerequisites

- Docker Engine.
- Docker Compose.
- Ollama installed and running on the host.
- The default generation model available in Ollama.
- A `.env` file created from `.env.example`.

The API container connects to host Ollama through:

```text
http://host.docker.internal:11434
```

The API port is published on the host loopback interface at port `18001`.

### 13.3 Build the image

From the repository root:

```bash
docker compose build api
```

The Dockerfile uses a multi-stage build. The builder installs the locked production dependency set, while the runtime image contains the application environment, required system libraries, and a non-root application user.

### 13.4 Provision the models

Run the dedicated provisioner:

```bash
docker compose --profile provision run --rm --no-deps model-provisioner
```

This operation:

- Uses the PlugRAG image.
- Enables Hugging Face network access for provisioning.
- Mounts the shared model-cache volume.
- Downloads the required model snapshots.
- Verifies offline loadability.
- Persists the manifest after successful verification.

The provisioner does not mount the Qdrant data volume.

### 13.5 Verify provisioned models

Run the offline check:

```bash
docker compose --profile provision run --rm --no-deps model-provisioner python -m plugrag.infrastructure.model_provisioning --check
```

This verifies the model snapshots, manifest, and offline runtime requirements without downloading models.

Do not proceed with API startup if provisioning or verification fails.

### 13.6 Start the API

After successful provisioning and verification:

```bash
docker compose up -d api
```

Inspect service state:

```bash
docker compose ps
```

Inspect logs:

```bash
docker compose logs api
```

Follow logs continuously:

```bash
docker compose logs -f api
```

### 13.7 Verify health

Liveness:

```bash
curl.exe -i http://127.0.0.1:18001/health
```

Readiness:

```bash
curl.exe -i http://127.0.0.1:18001/ready
```

The expected successful HTTP status for both checks is `200`.

The Docker image health check uses `/ready`.

### 13.8 Execute a live RAG request

```bash
curl.exe -i -sS --max-time 120 -X POST http://127.0.0.1:18001/v1/rag/query \
  -H "Content-Type: application/json" \
  -d "{\"query\":\"What does the indexed document say about the project?\"}"
```

A successful execution returns a structured RAG response.

The result depends on documents already indexed in the configured Qdrant collection. This request does not itself perform document ingestion.

### 13.9 Stop the deployment

Stop the API service:

```bash
docker compose stop api
```

Or stop the Compose application:

```bash
docker compose down
```

**Persistent-data warning:** Do not append `-v` when you intend to preserve model snapshots and Qdrant data. Named volumes are persistent deployment state.

### 13.10 Deployment lifecycle

The intended operational sequence is:

```text
Build image
    |
    v
Provision model snapshots
    |
    v
Verify offline model loading
    |
    v
Persist validated manifest
    |
    v
Start API
    |
    v
Validate liveness and readiness
    |
    v
Execute RAG request
```

---

## 14. HTTP API

PlugRAG exposes RAG execution through a FastAPI HTTP boundary.

### 14.1 Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Process liveness |
| `GET` | `/ready` | Application dependency readiness |
| `POST` | `/v1/rag/query` | Execute a RAG query |

Interactive API documentation is available through FastAPI's generated OpenAPI interface.

### 14.2 Liveness and readiness

**Liveness — `GET /health`**

Reports whether the HTTP application process is responding.

Illustrative response:

```json
{
  "status": "healthy",
  "service": "plugrag-api"
}
```

A successful liveness response does not prove that every dependency is usable.

**Readiness — `GET /ready`**

Reports whether application startup has completed and required runtime dependencies are ready.

Readiness is intended for deployment health checks and traffic eligibility decisions. It does not establish external guarantees such as backup integrity, multi-region availability, or disaster recovery.

### 14.3 RAG request

`POST /v1/rag/query`

Example:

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

Only `query` is required. The remaining fields are optional.

The request schema validates external inputs and rejects invalid requests, including:

- Blank queries.
- Invalid retrieval limits.
- Unknown request fields.
- Invalid prompt variable names.
- Non-finite numeric values.
- Empty filter objects.

The public request does not expose provider selection, model names, vector database paths, or other infrastructure configuration.

### 14.4 Response structure

A successful response contains:

- Overall execution status.
- Execution duration.
- Generated answer.
- Generation metadata.
- Selected evidence.
- Excluded evidence.
- Context accounting.
- Optional sanitized failure information.

Illustrative response:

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

This is an illustrative response, not a captured production response. Durations, token counts, and identifiers are example values.

### 14.5 Execution statuses and failures

| Status | Meaning |
|---|---|
| `completed` | RAG execution completed successfully |
| `incomplete` | Execution produced a partial or incomplete result |
| `no_evidence` | No usable evidence was available for generation |
| `failed` | Execution failed at an application stage |

Failure stages can include:

- `retrieval`
- `context_assembly`
- `prompt_construction`
- `generation`

Public failure information is sanitized. Raw provider exceptions and internal infrastructure diagnostics are not exposed through the HTTP response.

---

## 15. Evaluation and Testing

### 15.1 Demonstration scripts

Batch ingestion:

```bash
python scripts/demo_batch_ingestion.py
```

RAG pipeline:

```bash
python scripts/demo_rag_pipeline.py
```

Signed-threshold experiment:

```bash
python scripts/run_signed_threshold_experiment.py
```

These scripts are development and demonstration entry points, not production deployment commands.

### 15.2 Retrieval evaluation

The evaluation implementation includes:

- Precision@K.
- Recall@K.
- Reciprocal Rank@K.
- Per-case retrieval latency.
- Dataset-level metric aggregation.
- Per-case failure isolation.
- Evaluation run persistence.
- Benchmark comparison.

These metrics evaluate retrieval behaviour. They should not be interpreted as a complete evaluation of generated-answer correctness, factuality, faithfulness, or user satisfaction.

### 15.3 Automated testing

The test suite is organized by responsibility:

```text
tests/
├── unit/
├── integration/
├── contract/
└── e2e/
```

Unit-test coverage includes API contracts, settings validation, application lifecycle, dependency construction, model provisioning, context assembly, prompt construction, generation, retrieval, evaluation, and observability.

Integration tests verify interactions between application components, including ingestion and RAG workflows and request-correlation behaviour.

The contract and end-to-end directories are organizational boundaries. Comprehensive automated contract testing and a complete deployed-service end-to-end suite remain future work.

A manually executed Docker deployment and live RAG request have been verified, but manual deployment verification is not equivalent to an automated deployed-service test suite.

### 15.4 Quality commands

Run the full test suite:

```bash
pytest -q
```

Run Ruff:

```bash
ruff check .
```

Check formatting:

```bash
ruff format --check .
```

Check Python compilation:

```bash
python -m compileall -q src tests scripts
```

Check patch whitespace:

```bash
git diff --check
```

### 15.5 Reported validation baseline

The latest full regression result supplied for this development state:

| Check | Result |
|---|---|
| Full pytest suite | 2,166 passed |
| Ruff | Passed |
| `git diff --check` | Passed |

The test suite completed in 112.21 seconds.

This is a reported development validation result, not a guarantee that every future checkout, platform, or environment will reproduce the same result.

---

## 16. Configuration Reference

Configuration is centralized in the immutable `Settings` object and resolved through `Settings.from_env()`.

The settings module uses the standard library and does not initialize external services or infrastructure resources.

### 16.1 Application

| Variable | Default | Purpose |
|---|---|---|
| `APP_ENV` | `development` | Application environment |
| `APP_NAME` | `PlugRAG` | Application service name |
| `LOG_LEVEL` | `INFO` | Logging level |

Supported environments: `development`, `test`, `staging`, and `production`.

Supported logging levels: `DEBUG`, `INFO`, `WARNING`, `ERROR`, and `CRITICAL`.

### 16.2 Generation

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | Generation provider identifier |
| `LLM_MODEL` | `qwen2.5:0.5b` | Generation model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | Provider timeout in seconds |

### 16.3 Embeddings

| Variable | Default | Purpose |
|---|---|---|
| `EMBEDDING_PROVIDER` | `huggingface` | Embedding provider identifier |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Embedding model repository |
| `EMBEDDING_REVISION` | Unset | Optional configured model revision |
| `EMBEDDING_LOCAL_FILES_ONLY` | `true` | Restrict embedding loading to local files |
| `EMBEDDING_DIMENSIONS` | `384` | Expected embedding dimension |
| `EMBEDDING_DEVICE` | Unset | Optional embedding device |

### 16.4 Vector storage

| Variable | Default | Purpose |
|---|---|---|
| `VECTOR_STORE_PROVIDER` | `qdrant` | Vector-store provider identifier |
| `QDRANT_PERSIST_DIRECTORY` | `./data/qdrant` | Local Qdrant persistence directory |
| `QDRANT_COLLECTION_NAME` | `plugrag_chunks` | Collection name |

### 16.5 Chunking

| Variable | Default | Purpose |
|---|---|---|
| `CHUNK_SIZE` | `500` | Character-based chunk size |
| `CHUNK_OVERLAP` | `100` | Character overlap between chunks |

Chunk overlap must be smaller than chunk size.

### 16.6 Retrieval and context

| Variable | Default | Purpose |
|---|---|---|
| `RETRIEVAL_TOP_K` | `5` | Default retrieval limit |
| `CONTEXT_MAX_TOKENS` | `4096` | Context assembly token budget |

### 16.7 Tokenizer

| Variable | Default | Purpose |
|---|---|---|
| `TOKENIZER_MODEL` | `Qwen/Qwen2.5-0.5B` | Tokenizer model repository |
| `TOKENIZER_REVISION` | Unset | Optional configured tokenizer revision |
| `TOKENIZER_LOCAL_FILES_ONLY` | `true` | Restrict tokenizer loading to local files |

### 16.8 Observability

| Variable | Default | Purpose |
|---|---|---|
| `OBSERVABILITY_ENABLED` | `false` | Enable or disable telemetry |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://localhost:4318` | OTLP HTTP collector endpoint |

The endpoint must be an absolute HTTP or HTTPS URL. Credentials, query parameters, and fragments are rejected by settings validation.

### 16.9 Model cache and offline runtime

| Variable | Default or behaviour | Purpose |
|---|---|---|
| `HF_HOME` | `./data/model-cache` | Hugging Face cache root |
| `HF_HUB_CACHE` | Derived from `HF_HOME` | Model snapshot cache |
| `HF_HUB_OFFLINE` | Runtime-enforced | Hugging Face Hub offline policy |
| `TRANSFORMERS_OFFLINE` | Runtime-enforced | Transformers offline policy |

These variables belong to the model-provisioning and runtime environment; they are not all application `Settings` fields.

The Docker runtime uses `/app/model-cache`.

### 16.10 Provider boundary

Current supported provider identifiers:

| Category | Supported identifier |
|---|---|
| Generation | `ollama` |
| Embeddings | `huggingface` |
| Vector storage | `qdrant` |

These identifiers validate supported configuration. They do not represent a general-purpose runtime plugin registry or imply that arbitrary alternative providers can be selected dynamically.

---

## 17. Security and Operational Boundaries

PlugRAG includes controls intended to make local execution predictable and reduce accidental information exposure. These controls are not a substitute for a complete production security program.

### Implemented controls

- **Offline model runtime:** The Docker API service runs with Hugging Face offline flags enabled. Normal API startup is not intended to download model assets.
- **Immutable model identity:** The manifest records provisioned model revisions. Production configuration requires immutable commit revisions.
- **Fail-closed startup:** An absent or inconsistent model manifest prevents normal startup.
- **Sanitized errors:** The public API does not expose raw provider exceptions or internal infrastructure diagnostics.
- **Telemetry data minimization:** Instrumentation avoids recording prompts, document content, retrieved evidence, generated answers, and raw exception messages.
- **Request-body limit:** The API rejects request bodies larger than 1 MiB at the ASGI boundary. The limit is enforced against the actual received body, not only the `Content-Length` header.
- **Bounded ingestion:** File discovery and document loaders enforce resource limits to constrain file counts, directory depth, file sizes, records, pages, XML nesting, and archive expansion.
- **Local network binding:** The Compose configuration publishes the API on `127.0.0.1:18001`.

### Outstanding security and operational work

Authentication, authorization, rate limiting, and multi-tenant isolation are not implemented.

The supplied Compose configuration is intended for local deployment, not externally exposed production ingress.

Persistent Qdrant and model-cache volumes introduce operational responsibilities, including backup, recovery, capacity management, and controlled upgrades. A persistent volume alone does not provide backup or disaster recovery.

The API should not be exposed to untrusted clients without an appropriate security boundary.

---

## 18. Implementation Status and Roadmap

### 18.1 Current implementation status

| Area | Status | Notes |
|---|---|---|
| Domain models and interfaces | Implemented | Core contracts and models |
| Document ingestion | Implemented | Multi-format loader registry |
| Chunking and embedding | Implemented | Character-based and batch workflows |
| Vector storage | Implemented | In-memory and Qdrant |
| Retrieval | Implemented | Similarity search and filtering |
| Context assembly | Implemented | Token-budget enforcement |
| Prompt construction | Implemented | Versioned default prompt |
| Generation and orchestration | Implemented | Ollama and multi-stage RAG execution |
| HTTP API | Implemented | FastAPI application factory |
| Configuration | Implemented | Validated immutable settings |
| Model provisioning | Implemented | Download and offline verification |
| Manifest validation | Implemented | Startup resolution and revision pinning |
| Offline runtime | Implemented | Local-only model loading |
| Evaluation | Implemented | Retrieval metrics and persistence |
| Benchmark comparison | Implemented | Persisted evaluation comparison |
| Logging and correlation | Implemented | Structured logging and request correlation |
| OpenTelemetry | Implemented | Optional spans and metrics |
| Containerization | Implemented | Dockerfile and Compose services |
| Local deployment verification | Verified | Health, readiness, and live RAG request |
| Automated deployed E2E suite | Outstanding | Manual verification is not an automated suite |
| Contract testing | Outstanding | Comprehensive suite not implemented |
| Browser UI | Outstanding | Placeholder directory |
| Authentication and authorization | Outstanding | No production access-control layer |
| Multi-tenant isolation | Outstanding | No tenant boundary |
| Production alerting and dashboards | Outstanding | Collector-side operational setup remains |
| Backup and disaster recovery | Outstanding | Procedures and recovery validation remain |
| Production readiness | In progress | Further operational hardening required |

### 18.2 Verified local deployment

The following behaviours have been manually verified in the development environment:

- Docker image built successfully.
- Model provisioner executed successfully.
- Both model snapshots passed offline runtime checks.
- Manifest was persisted after verification.
- API started using the provisioned model manifest.
- API container reached healthy state.
- `/health` returned HTTP 200.
- `/ready` returned HTTP 200.
- A live RAG query returned HTTP 200 with `status=completed`.
- Existing Qdrant data was preserved during deployment verification.

This demonstrates a working local deployment path. It does not establish production availability, backup integrity, horizontal scalability, security certification, or disaster recovery.

### 18.3 Roadmap

**Phase 1 — Documentation and engineering audit**

- Keep documentation aligned with implementation.
- Verify installation and deployment instructions.
- Maintain accurate API contracts.
- Review dependency and configuration boundaries.
- Maintain a reproducible validation baseline.

**Phase 2 — Operational hardening**

- Define production configuration requirements.
- Establish secrets management.
- Review resource limits and capacity assumptions.
- Establish backup and restoration procedures.
- Define deployment and rollback procedures.

**Phase 3 — API security and traffic management**

- Introduce authentication and authorization.
- Define access-control boundaries.
- Introduce rate limiting.
- Establish request-size and timeout policies.
- Define multi-user requirements before implementing tenant isolation.

**Phase 4 — Observability operations**

- Integrate a telemetry collector.
- Define production dashboards and alerting thresholds.
- Establish service-level indicators.
- Document operational diagnosis procedures.
- Validate telemetry behaviour under failure conditions.

**Phase 5 — Automated deployment verification**

- Add automated contract tests.
- Add deployed-service end-to-end tests.
- Test restart and shutdown behaviour.
- Validate model-cache and Qdrant persistence.
- Validate recovery procedures.
- Automate deployment smoke checks.

**Phase 6 — Evaluation maturity**

- Expand retrieval evaluation datasets.
- Establish repeatable retrieval benchmarks.
- Evaluate generated-answer quality.
- Introduce faithfulness and groundedness evaluation.
- Track latency and resource usage alongside retrieval quality.
- Establish regression criteria for model and prompt changes.

**Phase 7 — Product development**

- Implement a user interface.
- Introduce conversation history where required.
- Define multi-user and tenant boundaries.
- Evaluate additional providers only when supported by explicit architectural and operational requirements.

Production readiness should be demonstrated through tested operational guarantees rather than inferred from architecture diagrams or deployment configuration.

---

## 19. Limitations

PlugRAG has a functioning RAG application and a verified local deployment foundation. It is not yet a fully hardened production platform.

| Area | Current limitation |
|---|---|
| Provider architecture | Runtime composition uses concrete Ollama, Sentence Transformers, Hugging Face tokenizer, and Qdrant adapters |
| Provider selection | Configuration identifiers do not provide a general-purpose dynamic provider registry |
| Storage | Default vector storage is local persistent Qdrant |
| Model execution | Explicit provisioning is required before offline API startup |
| API security | Authentication, authorization, and production rate limiting are not implemented |
| Multi-tenancy | Multi-user and tenant isolation are not implemented |
| Observability operations | Collector deployment, dashboards, alerting, and response procedures remain outstanding |
| Testing | Comprehensive contract and deployed-service end-to-end suites remain future work |
| Product | No browser UI or persistent conversational history is implemented |
| Evaluation | Retrieval metrics do not constitute a complete generated-answer quality framework |
| Operations | Backup, disaster recovery, production deployment architecture, and service-level objectives remain outstanding |

These limitations are explicit engineering work items. They should not be assumed to be solved by the current architecture or local deployment.

---

**PlugRAG — Modular by design. Evidence-grounded by execution. Built for engineering discipline.**