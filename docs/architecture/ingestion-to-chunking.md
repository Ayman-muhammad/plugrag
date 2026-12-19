
# Ingestion-to-Chunking Architecture

- **Project:** PlugRAG
- **Module:** Document Processing
- **Status:** Implemented
- **Architecture:** Modular Monolith
- **Last updated:** 2026-12-19

## 1. Purpose

This document describes the application-level integration between
PlugRAG's batch document ingestion and batch document chunking services.

The integration establishes the first complete document-processing
path in the platform:

    Source Files
        -> File Discovery
        -> Document Loading
        -> Duplicate Detection
        -> Document Collection
        -> Chunking
        -> Chunk Collection

The implementation reuses existing application services. It does not
introduce a new document loader or chunking algorithm.

## 2. Architectural context

PlugRAG follows a modular-monolith architecture as established by
ADR-001.

The document-processing workflow is implemented within one Python
application while maintaining distinct module responsibilities.

The integration is an orchestration concern. It coordinates existing
services without taking ownership of their internal algorithms.

## 3. Component responsibilities

### 3.1 File discovery

Component:

`FileDiscovery`

Responsibility:

- Discover supported and unsupported files in a source directory.
- Apply recursion and hidden-file policies.
- Return a deterministic file collection.

It does not extract document content.

### 3.2 Loader registry

Component:

`DocumentLoaderRegistry`

Responsibility:

- Resolve a file extension to its registered loader.
- Provide a consistent lookup mechanism for format-specific adapters.

It does not implement format parsing.

### 3.3 Document loaders

Infrastructure adapters are responsible for extracting content from
individual file formats.

Examples include:

- Plain text
- Markdown
- PDF
- Word documents
- PowerPoint
- Excel
- CSV
- JSON
- YAML
- HTML

Each loader returns domain `Document` objects.

### 3.4 Batch ingestion

Component:

`BatchIngestor`

Responsibility:

- Coordinate file discovery and loader resolution.
- Extract documents.
- Apply duplicate detection.
- Enrich document metadata with ingestion provenance.
- Isolate file-level failures.
- Produce a `BatchIngestionResult`.

The output is a collection of retained `Document` objects.

### 3.5 Batch chunking

Component:

`BatchChunker`

Responsibility:

- Accept a collection of domain `Document` objects.
- Delegate individual documents to a configured chunking strategy.
- Validate chunker outputs.
- Isolate document-level failures.
- Aggregate the generated `Chunk` objects.

The default strategy is `CharacterChunker`.

### 3.6 Integration orchestration

The demonstration script coordinates the application services:

1. Construct the default loader registry.
2. Construct the batch ingestor.
3. Ingest the source directory.
4. Obtain retained documents from the ingestion result.
5. Construct a batch chunker.
6. Pass the documents into the batch chunker.
7. Report the results.

The script is an executable integration example. It is not a
replacement for an application-level production orchestration API.

## 4. Data flow

### Input

A directory containing source files.

### Intermediate domain object

`Document`

A document contains:

- Document identity
- Extracted content
- Original source
- Metadata

### Output domain object

`Chunk`

A chunk contains:

- Chunk identity
- Parent document identity
- Original source
- Chunk content
- Chunk index
- Character start position
- Character end position
- Metadata

### Provenance

Ingestion metadata is stored under:

`Document.metadata["ingestion"]`

It includes:

- `source_path`
- `source_name`
- `file_extension`
- `content_sha256`

The chunking implementation preserves document metadata in generated
chunks. This allows downstream consumers to trace a chunk back to its
original source.

## 5. Failure boundaries

The pipeline has distinct failure boundaries.

### Discovery-level failures

Examples:

- Source directory does not exist.
- Source path cannot be accessed.

These failures are raised to the caller.

### File-level ingestion failures

Examples:

- Corrupted document.
- Loader exception.
- Invalid loader output.

These are captured in individual `FileIngestionResult` objects.
Other files can continue processing.

### Unsupported formats

Unsupported extensions are marked as skipped. They are not treated
as loader execution failures.

### Document-level chunking failures

A chunking exception or invalid chunker output is recorded in the
corresponding `DocumentChunkingResult`.

Other documents continue processing.

### Overall pipeline outcome

The demonstration returns a failure exit code if either stage
reports failures.

Skipped files and documents are reported separately and do not
automatically make the pipeline unsuccessful.

## 6. Duplicate detection

Duplicate detection currently operates on the SHA-256 fingerprint of
the extracted document content.

It detects exact content duplicates.

It does not detect:

- Semantically similar documents.
- Near-duplicates with different formatting.
- Documents with equivalent meaning but different wording.

Duplicate tracking is scoped to one ingestion invocation.

## 7. Design decisions

### Reuse existing application services

The integration does not duplicate ingestion or chunking logic.

### Preserve independent responsibilities

Ingestion does not depend on chunking. Chunking does not depend on
file loaders.

### Use domain objects as the integration contract

The handoff is a collection of `Document` objects, not file paths
or loader-specific representations.

### Preserve provenance

Document identity, source, metadata, and chunk character positions
support traceability.

### Keep the demonstration isolated

Sample files are created in a temporary directory and removed
automatically.

## 8. Current limitations

This milestone does not yet provide:

- Persistent ingestion state.
- Persistent chunk storage.
- Embedding generation.
- Vector indexing.
- Semantic retrieval.
- Query processing.
- LLM response generation.
- Asynchronous or distributed processing.
- Production monitoring or metrics export.

These capabilities belong to subsequent milestones.

## 9. Next architectural stage

The next planned processing boundary is embedding generation.

Expected conceptual flow:

    Documents
        -> Chunks
        -> Embedding Provider
        -> Embedding Vectors
        -> Vector Storage

Embedding generation should be implemented behind a replaceable
provider interface. The chunking service should not become responsible
for model loading or vector generation.

## 10. Verification

Run:

    pytest tests/integration/test_ingestion_to_chunking.py -v

Then:

    python -m ruff check .

Finally:

    pytest

Execute the demonstration with:

    python scripts/demo_rag_pipeline.py
