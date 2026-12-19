# PlugRAG

### A Modular, Local-First Retrieval-Augmented Generation Platform

**PlugRAG** is an extensible Retrieval-Augmented Generation (RAG) platform designed around explicit architectural boundaries, replaceable infrastructure adapters, and independently testable application services.

The project explores how to engineer a RAG system beyond the basic demonstration of loading documents, generating embeddings, and querying a vector database.

Its central engineering objective is to build a system in which document processing, embedding generation, vector persistence, and retrieval remain independently understandable, testable, and replaceable.

Rather than coupling the application to a particular model provider or database, PlugRAG separates domain contracts from infrastructure implementations. This makes it possible to experiment with different technologies without redesigning the entire application.

---

## Table of Contents

- [1. Project Vision](#1-project-vision)
- [2. Engineering Objectives](#2-engineering-objectives)
- [3. Architecture Overview](#3-architecture-overview)
- [4. Architectural Layers](#4-architectural-layers)
- [5. End-to-End Data Flow](#5-end-to-end-data-flow)
- [6. Core Capabilities](#6-core-capabilities)
- [7. Retrieval Architecture](#7-retrieval-architecture)
- [8. Vector Storage Strategy](#8-vector-storage-strategy)
- [9. Key Engineering Decisions](#9-key-engineering-decisions)
- [10. Project Structure](#10-project-structure)
- [11. Technology Stack](#11-technology-stack)
- [12. Installation and Setup](#12-installation-and-setup)
- [13. Running the Demonstrations](#13-running-the-demonstrations)
- [14. Testing and Quality Assurance](#14-testing-and-quality-assurance)
- [15. Design Principles](#15-design-principles)
- [16. Current Implementation Status](#16-current-implementation-status)
- [17. Roadmap](#17-roadmap)
- [18. Limitations and Future Engineering Work](#18-limitations-and-future-engineering-work)
- [19. Engineering Philosophy](#19-engineering-philosophy)

---

## 1. Project Vision

RAG systems are often introduced through a relatively simple pipeline:

1. Load documents.
2. Split text into chunks.
3. Generate embeddings.
4. Store vectors.
5. Retrieve relevant content.
6. Send retrieved context to a language model.

That pipeline explains the basic idea, but it does not fully address the engineering challenges of building a reliable RAG platform.

A production-oriented system must also consider:

- Document format diversity.
- Invalid and partially readable files.
- Duplicate content.
- Chunk provenance and traceability.
- Embedding model consistency.
- Vector dimension compatibility.
- Storage abstraction.
- Metadata-aware retrieval.
- Failure isolation.
- Reproducibility.
- Testability and observability.
- Future integration with generation and agentic workflows.

PlugRAG is being developed to investigate and address these concerns incrementally.

The long-term vision is:

> Bring your documents. Choose your models. Choose your storage. Build your RAG system without surrendering architectural control to a single provider.

---

## 2. Engineering Objectives

PlugRAG is guided by the following engineering objectives.

### 2.1 Architectural independence

Business rules should not depend directly on Qdrant, Sentence Transformers, or another external technology.

The domain defines the contracts. Infrastructure adapters implement them.

### 2.2 Replaceable components

The embedding provider and vector database should be replaceable without requiring changes throughout the application.

For example, the retrieval service should depend on a vector-store interface rather than importing Qdrant-specific classes.

### 2.3 Explicit data contracts

Documents, chunks, embeddings, and retrieval results should have well-defined structures and validation rules.

This reduces the likelihood of invalid data moving silently between processing stages.

### 2.4 Failure isolation

A single unsupported, corrupted, or unreadable document should not necessarily terminate an entire batch operation.

Processing results should preserve success, failure, and skip information.

### 2.5 Testability

Core application behavior should be testable without requiring:

- A running Qdrant server.
- A downloaded embedding model.
- An external LLM API.
- Network access.

This is supported through dependency injection, protocols, fake implementations, and the in-memory vector-store adapter.

### 2.6 Incremental extensibility

New capabilities should be introduced through explicit contracts and independently testable services rather than by continuously expanding a single orchestration class.

---

## 3. Architecture Overview

PlugRAG follows a **modular monolith architecture** with Clean Architecture and dependency-inversion principles.

It is a single Python project organized into logical modules with explicit responsibilities.

The architecture separates:

- Domain models and interfaces.
- Application use cases and orchestration.
- Infrastructure implementations.
- External integrations.

### 3.1 High-level architecture

```mermaid
flowchart TB
    USER["User / Future API or Interface"]

    subgraph APP["Application Layer"]
        ING["Batch Ingestion"]
        CHUNK["Batch Chunking"]
        EMB["Batch Embedding"]
        PIPE["Processing Pipelines"]
        RET["Vector Store Service"]
    end

    subgraph DOMAIN["Domain Layer"]
        MODELS["Document, Chunk, EmbeddedChunk"]
        CONTRACTS["DocumentLoader, TextEmbedder, VectorStore"]
        FILTER["VectorSearchFilter"]
        RESULT["VectorSearchResult"]
    end

    subgraph INFRA["Infrastructure Layer"]
        LOADERS["Document Loaders"]
        ST["Sentence Transformer Adapter"]
        MEMORY["In-Memory Vector Store"]
        QDRANT["Qdrant Vector Store"]
    end

    USER --> PIPE
    USER --> RET

    PIPE --> ING
    ING --> CHUNK
    CHUNK --> EMB
    EMB --> RET

    ING --> CONTRACTS
    CHUNK --> MODELS
    EMB --> CONTRACTS
    RET --> CONTRACTS

    CONTRACTS --> LOADERS
    CONTRACTS --> ST
    CONTRACTS --> MEMORY
    CONTRACTS --> QDRANT

    MODELS --> FILTER
    MODELS --> RESULT
```

The diagram represents architectural responsibilities and dependencies, not a claim that every future interface or integration is already implemented.

### 3.2 Dependency direction

The most important architectural rule is that dependencies point inward.

```text
Infrastructure
      |
      v
Application
      |
      v
Domain
```

The domain should not import infrastructure implementations.

The application coordinates operations through domain contracts.

Infrastructure provides concrete implementations of those contracts.

For example:

- `TextEmbedder` defines how text embedding is requested.
- `SentenceTransformerEmbedder` implements that contract.
- `VectorStore` defines storage and similarity-search operations.
- `QdrantVectorStore` implements those operations using Qdrant.
- `InMemoryVectorStore` provides an alternative implementation.

This allows the application to remain independent of the specific provider.

---

## 4. Architectural Layers

### 4.1 Domain layer

**Location:** `src/plugrag/domain/`

The domain layer defines the core concepts and contracts used throughout PlugRAG.

It contains no dependency on a particular vector database or embedding provider.

Important models include:

| Model | Responsibility |
|---|---|
| `Document` | Represents extracted source content and document metadata. |
| `Chunk` | Represents a segment of a document with positional information and provenance. |
| `EmbeddedChunk` | Associates a chunk with its vector representation and embedding-model identity. |
| `VectorSearchFilter` | Represents database-independent retrieval constraints. |
| `VectorSearchResult` | Represents a retrieved embedded chunk and its similarity score. |

Important interfaces include:

| Interface | Responsibility |
|---|---|
| `DocumentLoader` | Defines the document-loading contract. |
| `TextEmbedder` | Defines the text-embedding contract. |
| `VectorStore` | Defines the vector-persistence and retrieval contract. |

The domain also enforces important invariants.

Examples include:

- Document identifiers and content must be valid.
- Chunk boundaries must be consistent.
- Embeddings must contain valid numeric values.
- Vector dimensions must be consistent within a store.
- Embedding-model identity must remain consistent.
- Search filters must contain supported values.

These rules help prevent invalid state from spreading into infrastructure operations.

### 4.2 Application layer

**Location:** `src/plugrag/application/`

The application layer contains the use cases and coordinates interactions between domain objects and infrastructure adapters.

It answers questions such as:

- How should a directory of documents be ingested?
- How should duplicate documents be handled?
- How should documents be divided into chunks?
- How should chunks be embedded in batches?
- How should processed chunks be indexed?
- How should a natural-language query be converted into a vector search?

Key application services include:

**Ingestion**

- `FileDiscovery`
- `DocumentLoaderRegistry`
- `BatchIngestor`
- `DuplicateDetector`

**Chunking**

- `CharacterChunker`
- `BatchChunker`

**Embedding**

- `BatchEmbeddingService`

**Pipelines**

- `IngestionChunkingPipeline`
- `IngestionChunkingEmbeddingPipeline`

**Retrieval**

- `VectorStoreService`

The application layer also defines structured result objects.

Instead of returning an ambiguous success value, processing services provide information about individual operations, failures, skipped items, and aggregate outcomes.

This makes orchestration behavior easier to inspect and test.

### 4.3 Infrastructure layer

**Location:** `src/plugrag/infrastructure/`

The infrastructure layer contains concrete implementations of domain contracts.

Current infrastructure components include:

**Document loaders**

Support for formats including:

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

**Embedding**

`SentenceTransformerEmbedder` provides a concrete embedding implementation using Sentence Transformers.

The default model is:

`BAAI/bge-small-en-v1.5`

The adapter supports dependency injection of the underlying model, making it possible to test its behavior without downloading or loading a real model.

**Vector storage**

Two implementations currently exist:

- `InMemoryVectorStore`
- `QdrantVectorStore`

These implementations expose the same domain-level vector-store contract while using different persistence strategies.

---

## 5. End-to-End Data Flow

The document-processing pipeline is designed as a sequence of independently testable operations.

### 5.1 Ingestion

```text
Input directory or file
        |
        v
FileDiscovery
        |
        v
DocumentLoaderRegistry
        |
        v
Format-specific loader
        |
        v
Document objects
        |
        v
Duplicate detection
        |
        v
Ingestion results
```

Responsibilities include:

- Discovering files.
- Handling recursive directory traversal.
- Resolving loaders by file extension.
- Extracting content.
- Detecting exact duplicate extracted content.
- Recording source information.
- Preserving file-level processing outcomes.

The duplicate detector uses SHA-256 fingerprints of extracted UTF-8 content.

The current implementation performs exact-content duplicate detection. It does not attempt semantic duplicate detection or near-duplicate clustering.

### 5.2 Chunking

```text
Document
   |
   v
CharacterChunker
   |
   v
Chunk 0
Chunk 1
Chunk 2
...
   |
   v
BatchChunker
   |
   v
Chunking results
```

The current chunking strategy uses character-based splitting with configurable chunk size and overlap.

Default configuration:

| Parameter | Value |
|---|---:|
| Chunk size | 500 characters |
| Chunk overlap | 100 characters |

Chunking preserves:

- Document identity.
- Source information.
- Chunk index.
- Character start and end positions.
- Document metadata.

This information is important because retrieval should return not only relevant text, but also enough information to identify where that text originated.

Character-based chunking is intentionally a simple baseline. More advanced semantic, recursive, and structure-aware chunking strategies can be added behind the same application-level abstraction.

### 5.3 Embedding generation

```text
Chunk collection
       |
       v
BatchEmbeddingService
       |
       v
TextEmbedder interface
       |
       v
SentenceTransformerEmbedder
       |
       v
Embedding vectors
       |
       v
EmbeddedChunk objects
```

The embedding service separates batch orchestration from the embedding provider.

It validates:

- Input chunk objects.
- Duplicate chunk identifiers.
- Embedding result count.
- Vector dimensions.
- Numeric values.
- Finite vector values.
- Embedding-model identity.

The resulting `EmbeddedChunk` retains the original chunk alongside its vector and model identity.

This is important because a vector without its source content and provenance is insufficient for a useful retrieval system.

### 5.4 Indexing

Embedded chunks are passed to `VectorStoreService`.

The service validates the collection of embedded chunks before delegating persistence to the configured vector-store adapter.

The adapter is responsible for translating the domain representation into its storage-specific representation.

### 5.5 Retrieval

```text
Natural-language query
          |
          v
VectorStoreService
          |
          v
TextEmbedder
          |
          v
Query vector
          |
          v
VectorStore.search()
          |
          v
Similarity-ranked results
          |
          v
Original content and provenance
```

The retrieval service is responsible for converting a natural-language query into a vector and delegating the actual similarity search to the vector store.

The vector-store adapter performs similarity ranking and returns the corresponding stored content and metadata.

---

## 6. Core Capabilities

| Capability | Current implementation |
|---|---|
| File discovery | Recursive and configurable discovery |
| Document loading | Multiple text and structured formats |
| Loader registration | Extension-based loader registry |
| Duplicate detection | SHA-256 exact-content detection |
| Batch ingestion | Per-file result tracking and failure isolation |
| Chunking | Character-based chunking with overlap |
| Batch chunking | Per-document result tracking |
| Embedding | Sentence Transformers adapter |
| Batch embedding | Validation and per-chunk result tracking |
| Pipeline orchestration | Ingestion, chunking, and embedding pipelines |
| Vector storage | In-memory and persistent Qdrant adapters |
| Semantic search | Cosine similarity retrieval |
| Metadata filtering | Source, document ID, and top-level metadata |
| Provenance | Original content, source, document and chunk information |

These capabilities represent the implemented foundation, not a claim that the complete RAG generation or agentic workflow is already available.

---

## 7. Retrieval Architecture

Retrieval is a critical part of a RAG system because the quality of the retrieved context directly affects the usefulness of downstream generation.

PlugRAG separates retrieval orchestration from vector database implementation.

### 7.1 Retrieval service

`VectorStoreService` coordinates:

1. Natural-language query validation.
2. Query embedding.
3. Embedding-result validation.
4. Vector-store delegation.
5. Retrieval result delivery.

It does not directly depend on Qdrant.

### 7.2 Similarity ranking

The current retrieval implementations use cosine similarity.

For vectors \(A\) and \(B\):

\[
\operatorname{cosine}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Cosine similarity measures the angular similarity between two non-zero vectors.

The current implementation validates vector dimensions and rejects invalid or zero vectors.

### 7.3 Metadata filtering

`VectorSearchFilter` provides a database-independent representation of search constraints.

Supported conditions include:

- Exact source matching.
- Exact document ID matching.
- Exact top-level metadata matching.

Multiple supplied conditions use AND semantics.

For example:

```python
search_filter = VectorSearchFilter(
    source="finance.pdf",
    metadata={
        "category": "finance",
        "verified": True,
    },
)
```

The intended behavior is to return only records satisfying every supplied condition.

The in-memory adapter evaluates these conditions against stored records.

The Qdrant adapter translates them into native Qdrant payload-filter conditions.

This distinction is important: the application defines retrieval intent, while each adapter implements the corresponding storage operation.

---

## 8. Vector Storage Strategy

PlugRAG supports interchangeable vector-store implementations.

### 8.1 In-memory vector store

`InMemoryVectorStore` is designed for:

- Unit testing.
- Local experimentation.
- Small datasets.
- Deterministic retrieval tests.
- Learning vector-store behavior without external infrastructure.

It provides:

- Upsert operations.
- Batch upsert operations.
- Retrieval by chunk ID.
- Deletion.
- Similarity search.
- Filtering.
- Collection clearing.
- Record counting.

It also uses defensive copying to prevent external mutation of stored objects from silently modifying internal state.

### 8.2 Qdrant vector store

`QdrantVectorStore` provides persistent vector storage through Qdrant.

The implementation supports local persistent storage and dependency injection of an existing client.

Key engineering considerations include:

- Collection creation and validation.
- Vector dimension consistency.
- Embedding-model identity.
- Deterministic mapping of chunk IDs to Qdrant point IDs.
- Payload preservation.
- Native metadata filtering.
- Similarity search.
- Deletion and clearing.
- Reopening persistent storage.

The adapter uses cosine distance for vector similarity.

### 8.3 Why Qdrant?

Qdrant was selected as the primary persistent vector-store implementation because it provides a useful path from local development to more substantial retrieval infrastructure.

The decision also provides practical experience with:

- Collection configuration.
- Vector persistence.
- Payload design.
- Metadata filtering.
- Client lifecycle management.
- Storage adapter design.

This is an architectural choice, not a claim that Qdrant is universally superior to alternatives such as ChromaDB.

ChromaDB remains a reasonable choice for many local-first prototypes. The important design decision is keeping the vector-store implementation replaceable.

---

## 9. Key Engineering Decisions

The project uses architectural decisions to make trade-offs explicit rather than allowing implementation details to become accidental design constraints.

### ADR-001: Modular monolith

**Decision:** Use a modular monolith rather than starting with microservices.

**Reasoning:**

The project is still establishing its domain boundaries and core workflows.

A modular monolith makes it easier to:

- Develop and test the complete pipeline.
- Avoid premature network and deployment complexity.
- Maintain explicit module boundaries.
- Introduce service extraction only when there is a concrete operational reason.

Microservices may become appropriate when independent scaling, deployment, ownership, or availability requirements justify them.

### Decision: Domain-defined interfaces

**Decision:** Define storage and embedding contracts in the domain layer.

**Reasoning:**

Application services should depend on behavior rather than vendor-specific implementations.

This reduces coupling and allows adapters to be replaced independently.

### Decision: Batch-oriented application services

**Decision:** Use dedicated batch services for ingestion, chunking, and embedding.

**Reasoning:**

Processing multiple documents introduces partial failures, validation concerns, and aggregate reporting requirements.

Dedicated batch services make those behaviors explicit and independently testable.

### Decision: Preserve provenance

**Decision:** Retain document identity, source information, chunk positions, and metadata through processing.

**Reasoning:**

Retrieval must provide traceable evidence, not just isolated text fragments.

Provenance also supports future citation generation, debugging, evaluation, and document-level access control.

### Decision: Local-first infrastructure

**Decision:** Support local embedding and persistent vector storage.

**Reasoning:**

Local-first development improves reproducibility and reduces dependence on external services.

It also provides a useful foundation for experimenting with different models and infrastructure configurations.

### Decision: Explicit embedding-model identity

**Decision:** Associate embedded chunks with their embedding-model identity and enforce compatibility within a vector store.

**Reasoning:**

Vectors produced by incompatible embedding models should not be mixed casually.

Model identity and vector dimensions are important compatibility constraints for indexing and retrieval.

---

## 10. Project Structure

The repository follows a Python `src` layout.

```text
plugrag/
│
├── src/
│   └── plugrag/
│       │
│       ├── api/
│       │
│       ├── application/
│       │   ├── chunking/
│       │   ├── embeddings/
│       │   ├── generation/
│       │   ├── ingestion/
│       │   ├── pipeline/
│       │   └── retrieval/
│       │
│       ├── config/
│       │
│       ├── domain/
│       │   ├── exceptions/
│       │   ├── interfaces/
│       │   └── models/
│       │
│       ├── infrastructure/
│       │   ├── embeddings/
│       │   ├── llms/
│       │   ├── loaders/
│       │   └── vectorstores/
│       │
│       └── observability/
│
├── tests/
│   ├── contract/
│   ├── e2e/
│   ├── integration/
│   └── unit/
│
├── scripts/
│   ├── demo_batch_ingestion.py
│   └── demo_rag_pipeline.py
│
├── experiments/
│
├── docs/
│   ├── adr/
│   ├── architecture/
│   ├── learning/
│   └── operations/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── samples/
│
├── pyproject.toml
├── .env.example
├── .gitignore
└── README.md
```

Some directories, including API, generation, configuration, and observability, are architectural extension points. Their presence does not imply that the corresponding production functionality is complete.

---

## 11. Technology Stack

| Area | Technology | Purpose |
|---|---|---|
| Language | Python 3.11+ | Core implementation |
| Packaging | Setuptools | Project packaging |
| Embeddings | Sentence Transformers | Text embedding generation |
| Default embedding model | BAAI/bge-small-en-v1.5 | Semantic vector representation |
| Vector database | Qdrant | Persistent vector storage |
| Testing | Pytest | Unit and integration testing |
| Static analysis | Ruff | Linting and code quality |
| Type checking | Mypy | Static type checking |
| Numerical operations | NumPy | Embedding vector processing |
| Local LLM direction | Ollama | Planned generation integration |

The current implementation is Python-first. FastAPI, a user interface, and LLM generation are future integration areas rather than completed capabilities.

---

## 12. Installation and Setup

### 12.1 Requirements

- Python 3.11 or later.
- Git.
- A supported operating system.
- Internet access for initial dependency and model downloads.

### 12.2 Clone the repository

```bash
git clone <repository-url>
cd plugrag
```

### 12.3 Create a virtual environment

Windows:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 12.4 Install the project

Install the development and optional runtime dependencies:

```bash
python -m pip install --upgrade pip

pip install -e ".[dev,embeddings,documents,qdrant]"
```

This installs:

- Development and testing tools.
- Sentence Transformers and NumPy.
- Document-processing dependencies.
- Qdrant client.

### 12.5 Environment configuration

Copy `.env.example` to `.env` if you are using environment-based configuration in your local workflow.

The example configuration documents the intended provider and model settings.

The current implementation does not yet provide a complete centralized environment-configuration system, so the presence of an environment variable does not automatically mean every service consumes it.

---

## 13. Running the Demonstrations

PlugRAG includes scripts demonstrating document ingestion and pipeline orchestration.

### Batch ingestion

```bash
python scripts/demo_batch_ingestion.py
```

### Ingestion-to-embedding pipeline

```bash
python scripts/demo_rag_pipeline.py
```

These scripts demonstrate processing workflows. They are not a claim that a complete interactive RAG chatbot or HTTP API is already available.

---

## 14. Testing and Quality Assurance

Testing is an important part of the architecture, not simply a final verification step.

PlugRAG uses unit and integration tests to verify behavior at individual module boundaries and across connected workflows.

### 14.1 Run the full test suite

```bash
pytest
```

### 14.2 Run tests with verbose output

```bash
pytest -v
```

### 14.3 Run static linting

```bash
ruff check .
```

### 14.4 Automatically fix supported lint issues

```bash
ruff check . --fix
```

Review the changes made by automatic fixes before accepting them.

### 14.5 Test architecture boundaries

Examples of behaviors covered by the test suite include:

- Loader registration and resolution.
- File discovery and hidden-file handling.
- Duplicate-content detection.
- Per-file ingestion failure isolation.
- Chunk boundaries and overlap.
- Embedding validation.
- Batch processing outcomes.
- Vector dimension compatibility.
- Model identity consistency.
- In-memory vector-store behavior.
- Qdrant persistence.
- Metadata-aware filtering.
- Retrieval ranking.
- Application-service validation.

### 14.6 Current test baseline

**Last verified baseline: 435 passing tests.**

```text
435 passed
Ruff: All checks passed
```

This is the verified result for the current development milestone, not a permanent guarantee that future changes will retain the same result.

---

## 15. Design Principles

The following principles guide implementation decisions.

### Separation of concerns

Document loading, chunking, embedding, indexing, and retrieval have distinct responsibilities.

### Dependency inversion

High-level application services depend on domain contracts rather than concrete infrastructure classes.

### Composition over unnecessary inheritance

Services receive their dependencies through constructors, making their behavior easier to reason about and test.

### Explicit validation

Invalid inputs and incompatible vectors should fail clearly rather than producing silent data corruption.

### Failure isolation

Batch operations should preserve information about individual failures where possible.

### Provenance preservation

A retrieved chunk should retain enough information to identify its original document and location.

### Deterministic behavior

Where practical, operations such as file discovery, duplicate detection, and in-memory ranking should produce predictable results.

### Testable infrastructure

External infrastructure should be replaceable with test implementations where the application behavior does not require the real service.

### Avoid premature distribution

The project favors well-defined module boundaries over premature microservice decomposition.

---

## 16. Current Implementation Status

PlugRAG is being developed incrementally.

The following table distinguishes implemented capabilities from future work.

| Component | Status |
|---|---|
| Modular project structure | Implemented |
| Domain models and contracts | Implemented |
| Document loader registry | Implemented |
| File discovery | Implemented |
| Document loaders | Implemented |
| Duplicate detection | Implemented |
| Batch ingestion | Implemented |
| Character-based chunking | Implemented |
| Batch chunking | Implemented |
| Sentence Transformers adapter | Implemented |
| Batch embedding service | Implemented |
| Ingestion-to-embedding pipeline | Implemented |
| In-memory vector store | Implemented |
| Persistent Qdrant adapter | Implemented |
| Semantic vector search | Implemented |
| Metadata-aware retrieval | Implemented |
| HTTP API | Planned |
| LLM generation integration | Planned |
| Conversational RAG interface | Planned |
| Advanced retrieval strategies | Planned |
| Retrieval evaluation framework | Planned |
| Production observability | Planned |
| Agentic workflows | Planned |

The distinction between implemented and planned functionality is intentional. Architecture should communicate what the software can actually do, not merely what its directory structure suggests.

---

## 17. Roadmap

The roadmap prioritizes architectural correctness before adding higher-level product functionality.

### Phase 1 — Foundation and document processing

- Establish domain boundaries.
- Implement document loading.
- Implement file discovery and duplicate detection.
- Implement batch ingestion.
- Implement chunking.
- Build reusable processing pipelines.

**Status: Implemented.**

### Phase 2 — Embeddings and vector infrastructure

- Define embedding contracts.
- Implement Sentence Transformers integration.
- Implement batch embedding.
- Introduce embedded-chunk domain models.
- Implement in-memory vector storage.
- Implement persistent Qdrant storage.
- Validate model and vector compatibility.

**Status: Implemented.**

### Phase 3 — Retrieval engine

- Define retrieval contracts.
- Implement semantic similarity search.
- Introduce metadata filtering.
- Improve retrieval configuration.
- Add relevance thresholds.
- Strengthen provenance handling.
- Build retrieval evaluation capabilities.

**Status: In progress.**

### Phase 4 — LLM integration and generation

- Define an LLM provider contract.
- Implement local Ollama integration.
- Design prompt construction.
- Build context assembly.
- Implement grounded response generation.
- Preserve source references in generated answers.

### Phase 5 — API and application interface

- Introduce FastAPI.
- Expose ingestion and retrieval operations.
- Add request validation.
- Implement API error handling.
- Introduce authentication and authorization where required.
- Build a usable interface.

### Phase 6 — Advanced retrieval

Potential capabilities:

- Hybrid retrieval.
- Sparse and dense retrieval.
- Query transformation.
- Query expansion.
- Reranking.
- Context compression.
- Parent-child retrieval.
- Multi-query retrieval.

Each technique will be evaluated against measurable retrieval quality rather than introduced simply because it is available.

### Phase 7 — Evaluation and observability

- Retrieval benchmark datasets.
- Precision@K.
- Recall@K.
- Mean Reciprocal Rank.
- Normalized Discounted Cumulative Gain.
- Latency measurements.
- Structured logging.
- Pipeline tracing.
- Failure and throughput monitoring.

### Phase 8 — Agentic RAG

- Tool interfaces.
- Agent orchestration.
- Controlled retrieval tools.
- Multi-step workflows.
- State management.
- Execution limits and safety boundaries.
- Workflow evaluation.

---

## 18. Limitations and Future Engineering Work

The current implementation is an evolving RAG foundation rather than a production-ready enterprise platform.

Important areas of future engineering work include:

**Chunking quality**

Character-based chunking provides a useful baseline but does not understand document semantics, headings, tables, or sentence boundaries.

**Retrieval quality**

Cosine similarity alone does not guarantee that retrieved content is relevant. Relevance thresholds, hybrid retrieval, reranking, and evaluation are planned improvements.

**Persistence and migrations**

The Qdrant adapter supports local persistence, but production collection lifecycle management, migrations, backups, and operational recovery need further development.

**Security**

Production document ingestion and retrieval will require access-control policies, secure configuration, tenant isolation, and appropriate handling of untrusted document content.

**Scalability**

The current application services provide a foundation for batch processing. Distributed ingestion, asynchronous jobs, backpressure, and horizontal scaling remain future work.

**Observability**

Structured operational telemetry, tracing, metrics, and retrieval diagnostics need to be developed before production deployment.

**Generation quality**

The project has not yet completed its LLM generation and grounded-answer evaluation layers.

These limitations are part of the development plan, not hidden assumptions about the current system.

---

## 19. Engineering Philosophy

PlugRAG is being built with a particular engineering philosophy:

**Understand the boundary before implementing the component.**

A vector database is not the architecture. An embedding model is not the architecture. A RAG pipeline is not automatically a reliable system simply because its stages execute successfully.

A reliable platform requires explicit contracts, validated data, controlled dependencies, observable failures, reproducible tests, and measurable retrieval quality.

The goal is not merely to make RAG work.

The goal is to understand why it works, where it can fail, how its components interact, and how to evolve it without losing control of the system.

---

**PlugRAG — Modular by design. Local-first by default. Built with engineering discipline.**