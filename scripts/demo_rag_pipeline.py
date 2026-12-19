
"""
PlugRAG — End-to-End Document Processing Pipeline Demonstration.

Purpose:
    Demonstrate the reusable application-level ingestion-to-chunking
    pipeline using realistic, multi-format sample documents.

Pipeline:
    Sample files
        -> File discovery
        -> Document loader registry
        -> Batch ingestion
        -> Duplicate filtering
        -> Document chunking
        -> Pipeline result
        -> Chunk provenance report

Engineering characteristics:
    - Uses the reusable IngestionChunkingPipeline application service.
    - Uses the real default document loader registry.
    - Creates demonstration data in an isolated temporary directory.
    - Does not modify the repository's data directory.
    - Reports aggregate and individual stage outcomes.
    - Preserves document and source provenance.
    - Reports pipeline execution duration and errors.
    - Returns a non-zero exit code when the pipeline fails.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from plugrag.application.chunking import BatchChunker, CharacterChunker
from plugrag.application.ingestion import (
    BatchIngestor,
    build_default_loader_registry,
)
from plugrag.application.pipeline import (
    IngestionChunkingPipeline,
    PipelineResult,
    PipelineStatus,
)

if TYPE_CHECKING:
    from plugrag.application.chunking import BatchChunkingResult
    from plugrag.application.ingestion import BatchIngestionResult


# Keep demonstration settings explicit and reproducible.
CHUNK_SIZE = 240
CHUNK_OVERLAP = 40
MAX_CHUNK_PREVIEW_LENGTH = 180


def create_sample_files(directory: Path) -> None:
    """
    Create a deterministic, multi-format sample knowledge collection.

    Numbered filenames ensure the original text file is processed
    before its exact duplicate by deterministic file discovery order.
    """

    knowledge_content = (
        "Retrieval-Augmented Generation (RAG) combines information "
        "retrieval with language generation. A retriever searches a "
        "knowledge base for relevant information. The retrieved context "
        "is then supplied to a language model so that its response can "
        "be grounded in external information rather than relying only "
        "on information stored in the model's parameters. "
        "A complete RAG pipeline commonly includes ingestion, document "
        "normalization, chunking, embedding generation, vector indexing, "
        "retrieval, context assembly, and response generation. "
    ) * 3

    (directory / "01_knowledge.txt").write_text(
        knowledge_content,
        encoding="utf-8",
    )

    # This file deliberately duplicates the extracted content above.
    (directory / "02_duplicate.txt").write_text(
        knowledge_content,
        encoding="utf-8",
    )

    markdown_content = """# Vector Search

Vector search compares numerical representations of information.

## Embeddings

An embedding model maps text into a vector space. Text with related
meaning can have vectors that are close to one another.

## Retrieval

A retrieval system uses a query embedding to find relevant stored
vectors and return their associated document chunks.
"""

    (directory / "03_vector_search.md").write_text(
        markdown_content,
        encoding="utf-8",
    )

    json_content = {
        "project": "PlugRAG",
        "module": "document_processing",
        "responsibilities": [
            "document ingestion",
            "content extraction",
            "duplicate detection",
            "document chunking",
        ],
    }

    (directory / "04_project.json").write_text(
        json.dumps(json_content, indent=4),
        encoding="utf-8",
    )

    csv_rows = [
        ["component", "responsibility"],
        ["ingestion", "Extract source documents"],
        ["chunking", "Split documents into manageable units"],
        ["embedding", "Convert text into numerical vectors"],
        ["retrieval", "Find relevant document chunks"],
    ]

    with (directory / "05_components.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as csv_file:
        writer = csv.writer(csv_file)
        writer.writerows(csv_rows)

    # Unsupported files should be skipped, not crash the batch.
    (directory / "06_unsupported.bin").write_bytes(
        b"\x00\x01\x02\x03"
    )


def print_section(title: str) -> None:
    """Print a consistent report section heading."""

    print(f"\n{title}")
    print("=" * 78)


def print_ingestion_report(
    result: BatchIngestionResult,
) -> None:
    """Display aggregate and per-file ingestion outcomes."""

    print_section("STAGE 1 — DOCUMENT INGESTION")

    print(f"Source directory:       {result.source}")
    print(f"Files discovered:       {result.files_discovered}")
    print(f"Files succeeded:        {result.files_succeeded}")
    print(f"Files failed:           {result.files_failed}")
    print(f"Files skipped:          {result.files_skipped}")
    print(f"Documents extracted:    {result.documents_extracted}")
    print(f"Documents retained:     {result.documents_ingested}")
    print(f"Duplicate documents:    {result.duplicates_skipped}")

    print("\nPer-file outcomes")
    print("-" * 78)

    for file_result in result.files:
        print(
            f"{file_result.source_path.name:<28}"
            f"status={file_result.status.value:<8}"
            f"extracted={file_result.documents_extracted:<4}"
            f"retained={file_result.documents_ingested:<4}"
            f"duplicates={file_result.duplicates_skipped}"
        )

        if file_result.reason:
            print(f"    Reason: {file_result.reason}")

        if file_result.error_type:
            print(f"    Error: {file_result.error_type}")
            print(f"    Details: {file_result.error_message}")


def print_chunking_report(
    result: BatchChunkingResult,
) -> None:
    """Display aggregate and per-document chunking outcomes."""

    print_section("STAGE 2 — DOCUMENT CHUNKING")

    print(f"Documents processed:    {result.documents_processed}")
    print(f"Documents succeeded:    {result.documents_succeeded}")
    print(f"Documents failed:       {result.documents_failed}")
    print(f"Documents skipped:      {result.documents_skipped}")
    print(f"Chunks created:         {result.chunks_created}")

    print("\nPer-document outcomes")
    print("-" * 78)

    for document_result in result.documents:
        print(
            f"{document_result.document_id:<30}"
            f"status={document_result.status.value:<8}"
            f"chunks={document_result.chunks_created:<4}"
            f"source={document_result.source}"
        )

        if document_result.reason:
            print(f"    Reason: {document_result.reason}")

        if document_result.error_type:
            print(f"    Error: {document_result.error_type}")
            print(f"    Details: {document_result.error_message}")


def print_chunk_details(
    result: BatchChunkingResult,
) -> None:
    """Display chunk content and source-document provenance."""

    print_section("CHUNK DETAILS AND PROVENANCE")

    for chunk in result.chunks:
        ingestion_metadata = chunk.metadata.get("ingestion", {})

        preview = chunk.content[:MAX_CHUNK_PREVIEW_LENGTH]

        if len(chunk.content) > MAX_CHUNK_PREVIEW_LENGTH:
            preview += "..."

        print(f"\nChunk ID:       {chunk.chunk_id}")
        print(f"Document ID:    {chunk.document_id}")
        print(f"Source:         {chunk.source}")
        print(f"Chunk index:    {chunk.chunk_index}")
        print(f"Character span: {chunk.start_char}–{chunk.end_char}")
        print(f"Content length: {len(chunk.content)}")

        print(
            "File extension: "
            f"{ingestion_metadata.get('file_extension', 'unavailable')}"
        )

        print(f"Content preview: {preview!r}")


def print_pipeline_summary(result: PipelineResult) -> None:
    """Display the unified application pipeline execution report."""

    print_section("PIPELINE EXECUTION SUMMARY")

    print(f"Input source:            {result.source}")
    print(f"Pipeline status:         {result.status.value.upper()}")
    print(f"Execution duration:      {result.duration_seconds:.6f} seconds")
    print(f"Documents ingested:      {result.documents_ingested}")
    print(f"Chunks generated:        {result.chunks_created}")

    if result.ingestion_result is not None:
        print(
            "Ingestion stage:         "
            f"{'SUCCESS' if result.ingestion_result.is_successful else 'FAILURE'}"
        )
    else:
        print("Ingestion stage:         NOT COMPLETED")

    if result.chunking_result is not None:
        print(
            "Chunking stage:          "
            f"{'SUCCESS' if result.chunking_result.is_successful else 'FAILURE'}"
        )
    else:
        print("Chunking stage:          NOT COMPLETED")

    if result.error_type is not None:
        print(f"Error stage:             {result.error_stage}")
        print(f"Error type:              {result.error_type}")
        print(f"Error message:           {result.error_message}")

    print(
        "Overall pipeline:        "
        f"{result.status.value.upper()}"
    )


def run_pipeline(sample_directory: Path) -> PipelineResult:
    """
    Execute the reusable application-level processing pipeline.

    This function assembles the dependencies and delegates all
    orchestration to IngestionChunkingPipeline.
    """

    # Construct the ingestion service using the default loader registry.
    ingestor = BatchIngestor(
        registry=build_default_loader_registry(),
    )

    # Configure the individual document chunking algorithm.
    character_chunker = CharacterChunker(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    # Construct the batch chunking service.

    batch_chunker = BatchChunker(
        chunker=character_chunker,
    )

    # The application pipeline coordinates both services.
    pipeline = IngestionChunkingPipeline(
        ingestor=ingestor,
        chunker=batch_chunker,
    )

    # One public call executes the complete processing workflow.
    result = pipeline.run(sample_directory)

    # Display available stage reports.
    if result.ingestion_result is not None:
        print_ingestion_report(result.ingestion_result)

    if result.chunking_result is not None:
        print_chunking_report(result.chunking_result)
        print_chunk_details(result.chunking_result)

    print_pipeline_summary(result)

    return result


def main() -> int:
    """Create isolated sample data and run the demonstration."""

    print("PLUGRAG — REUSABLE DOCUMENT PROCESSING PIPELINE")
    print("=" * 78)

    print(f"Chunk size:             {CHUNK_SIZE}")
    print(f"Chunk overlap:          {CHUNK_OVERLAP}")

    with TemporaryDirectory(
        prefix="plugrag_pipeline_demo_",
    ) as temporary_directory:
        sample_directory = Path(temporary_directory)

        create_sample_files(sample_directory)

        print(
            f"\nSample files created:   "
            f"{len(list(sample_directory.iterdir()))}"
        )

        try:
            result = run_pipeline(sample_directory)

        except Exception as error:  # noqa: BLE001
            # Final safety boundary for the executable demonstration.
            # Application services and the pipeline already handle
            # their expected processing failure boundaries.
            print("\nDEMONSTRATION EXECUTION ERROR")
            print(f"{type(error).__name__}: {error}")
            return 1

    print("\nTemporary sample files have been cleaned up.")

    return (
        0
        if result.status in (
            PipelineStatus.SUCCESS,
            PipelineStatus.PARTIAL_SUCCESS,
        )
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
