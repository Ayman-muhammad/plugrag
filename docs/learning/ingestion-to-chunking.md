
# Learning Notes: Ingestion-to-Chunking

## 1. What problem does this integration solve?

A RAG system needs to transform source files into smaller units
that can later be embedded and retrieved.

A source file is not yet a retrieval-ready representation.

The ingestion stage extracts content. The chunking stage divides
that content into manageable segments.

These are separate responsibilities.

## 2. Understand the processing sequence

### Stage 1: File discovery

The system finds files in a directory.

Discovery is concerned with filesystem traversal, not document meaning.

### Stage 2: Document loading

A loader extracts content from a particular file format.

For example, a PDF loader extracts textual content from a PDF.

The loader produces a domain `Document`.

### Stage 3: Duplicate detection

PlugRAG calculates a SHA-256 fingerprint of extracted content.

If the same content has already been retained in the current batch,
the duplicate can be skipped.

This is exact-content deduplication, not semantic deduplication.

### Stage 4: Document chunking

A chunking strategy divides the document into smaller pieces.

The current `CharacterChunker` uses character positions.

For example:

    Document length: 1,000 characters
    Chunk size:       240 characters
    Overlap:           40 characters

The step between chunk starts is:

    Step = Chunk size - Overlap

    Step = 240 - 40
         = 200 characters

Overlap retains context across neighboring chunks.

### Stage 5: Provenance

Each chunk retains:

- Its own chunk ID.
- Its parent document ID.
- Its source.
- Its character positions.
- Its document metadata.

This is important because retrieval must eventually identify
which source document supports a retrieved chunk.

## 3. Why not combine ingestion and chunking?

Combining both responsibilities into one large service creates
unnecessary coupling.

Consider these changes:

- A new PDF loader should not require changes to chunking.
- A new semantic chunking algorithm should not require changes
  to file discovery.
- A new file format should not require changes to embeddings.

Separate services make those changes easier to isolate and test.

## 4. Why use domain objects as the handoff?

The ingestion service returns `Document` objects.

The chunking service accepts `Document` objects.

Neither service needs to understand the internal implementation
of the other.

This creates a stable application boundary.

## 5. Failure isolation

A batch may contain many files.

One corrupted file should not necessarily prevent the remaining
files from being processed.

Likewise, one document that fails chunking should not necessarily
prevent other documents from being chunked.

PlugRAG records outcomes independently at both stages.

Remember:

- Failed means processing encountered an error.
- Skipped means processing was intentionally not performed or
  produced no usable output.
- Successful means the operation completed successfully.

## 6. Important distinction: chunks are not embeddings

A chunk is text plus metadata and positional information.

An embedding is a numerical vector representing content in a
learned vector space.

For example:

    Chunk:
        "Retrieval combines search with generation."

    Embedding:
        [-0.12, 0.08, 0.31, ...]

Chunking prepares the text for embedding. It does not generate
the vector itself.

## 7. Interview preparation

### Question 1

Why separate ingestion from chunking?

Suggested answer:

"Ingestion is responsible for discovering files, resolving loaders,
extracting content, and producing normalized domain documents.
Chunking consumes those documents and applies a splitting strategy.
Separating the responsibilities allows each stage to evolve and
be tested independently."

### Question 2

How do you trace a chunk to its original document?

Suggested answer:

"Each chunk retains the parent document ID and source. It also
preserves metadata inherited from the document, including ingestion
provenance. Character offsets provide positional traceability."

### Question 3

How do you handle a corrupted document in a batch?

Suggested answer:

"The batch ingestor isolates failures at the file boundary.
It records the exception details in the file result and continues
processing other files. The overall result exposes aggregate
success and failure counts."

### Question 4

Does SHA-256 detect semantically similar documents?

Suggested answer:

"No. It detects identical extracted content. Detecting semantic
similarity requires a different mechanism, such as comparing
embeddings or using similarity-based duplicate detection."

### Question 5

Why is chunk overlap useful?

Suggested answer:

"Overlap preserves some contextual continuity between neighboring
chunks. Without overlap, a sentence or concept split at a boundary
may lose important context when retrieved independently."

## 8. What comes next?

The next stage is embedding generation.

The embedding component should:

1. Accept chunk content.
2. Call a configurable embedding provider.
3. Return numerical vectors.
4. Preserve chunk identity.
5. Validate vector dimensions.
6. Make the vectors available to the storage layer.

The embedding provider should be replaceable without changing
the ingestion or chunking services.
