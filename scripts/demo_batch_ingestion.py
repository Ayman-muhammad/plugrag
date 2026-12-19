
"""
PlugRAG — Batch Ingestion Demonstration.

Demonstrates:
    - Temporary multi-format sample creation.
    - Default document loader registry.
    - Directory discovery.
    - Multi-file document extraction.
    - Exact-content duplicate detection.
    - Unsupported-file handling.
    - Ingestion metadata and provenance reporting.

All sample files are created in a temporary directory and removed
automatically when the demonstration finishes.
"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from plugrag.application.ingestion import (
    BatchIngestor,
    IngestionStatus,
    build_default_loader_registry,
)


def create_sample_files(directory: Path) -> None:
    """Create sample documents in several supported formats."""

    # Plain text document.
    text_content = (
        "Retrieval-Augmented Generation combines information retrieval "
        "with language generation. A retriever finds relevant information "
        "from a knowledge base, and a language model uses that information "
        "to generate a grounded response."
    )

    (directory / "knowledge.txt").write_text(
        text_content,
        encoding="utf-8",
    )

    # Exact duplicate of the plain text document.
    (directory / "duplicate.txt").write_text(
        text_content,
        encoding="utf-8",
    )

    # Markdown document.
    markdown_content = """# Vector Databases

Vector databases store numerical representations of data.

## Similarity Search

A query embedding can be compared with stored embeddings
to retrieve semantically relevant information.
"""

    (directory / "guide.md").write_text(
        markdown_content,
        encoding="utf-8",
    )

    # JSON document.
    json_content = {
        "project": "PlugRAG",
        "component": "Ingestion",
        "description": "A modular document ingestion pipeline.",
        "features": [
            "File discovery",
            "Document extraction",
            "Duplicate detection",
        ],
    }

    (directory / "project.json").write_text(
        json.dumps(json_content, indent=4),
        encoding="utf-8",
    )

    # CSV document.
    csv_rows = [
        ["component", "responsibility"],
        ["ingestion", "Extract document content"],
        ["chunking", "Split documents into chunks"],
        ["retrieval", "Find relevant chunks"],
    ]

    with (directory / "components.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as csv_file:
        writer = csv.writer(csv_file)
        writer.writerows(csv_rows)

    # Unsupported format: should be skipped, not crash the batch.
    (directory / "unsupported.bin").write_bytes(
        b"\x00\x01\x02\x03"
    )


def print_batch_report(result) -> None:
    """Display a readable summary of the ingestion result."""

    print("\nBATCH INGESTION REPORT")
    print("=" * 65)

    print(f"Files discovered: {len(result.files)}")

    for status in IngestionStatus:
        count = sum(
            file_result.status is status
            for file_result in result.files
        )
        print(f"Files {status.value}: {count}")

    total_documents = sum(
        len(file_result.documents)
        for file_result in result.files
    )

    total_extracted = sum(
        file_result.documents_extracted
        for file_result in result.files
    )

    total_duplicates = sum(
        file_result.duplicates_skipped
        for file_result in result.files
    )

    print(f"Documents extracted: {total_extracted}")
    print(f"Documents retained: {total_documents}")
    print(f"Duplicates skipped: {total_duplicates}")

    print("\nPER-FILE RESULTS")
    print("-" * 65)

    for file_result in result.files:
        print(f"\nFile: {file_result.source_path.name}")
        print(f"Status: {file_result.status.value}")
        print(f"Documents extracted: {file_result.documents_extracted}")
        print(f"Documents retained: {len(file_result.documents)}")
        print(f"Duplicates skipped: {file_result.duplicates_skipped}")

        if file_result.reason:
            print(f"Reason: {file_result.reason}")

        if file_result.error_type:
            print(f"Error type: {file_result.error_type}")
            print(f"Error message: {file_result.error_message}")

    print("\nRETAINED DOCUMENTS")
    print("-" * 65)

    for file_result in result.files:
        for document in file_result.documents:
            ingestion_metadata = document.metadata.get(
                "ingestion",
                {},
            )

            print(f"\nDocument ID: {document.document_id}")
            print(f"Source: {document.source}")
            print(f"Content length: {len(document.content)} characters")
            print(f"Format: {ingestion_metadata.get('file_extension')}")
            print(f"SHA-256: {ingestion_metadata.get('content_sha256')}")
            print(f"Content preview: {document.content[:150]!r}")

    print("\n" + "=" * 65)


def main() -> None:
    """Run the batch ingestion demonstration."""

    print("PLUGRAG — BATCH INGESTION DEMONSTRATION")
    print("=" * 65)

    with TemporaryDirectory(
        prefix="plugrag_ingestion_demo_"
    ) as temporary_directory:

        sample_directory = Path(temporary_directory)

        create_sample_files(sample_directory)

        print(f"\nSample directory: {sample_directory}")
        print(f"Sample files created: {len(list(sample_directory.iterdir()))}")

        registry = build_default_loader_registry()

        ingestor = BatchIngestor(
            registry=registry,
        )

        result = ingestor.ingest(sample_directory)

        print_batch_report(result)

    print("\nTemporary demonstration files have been cleaned up.")


if __name__ == "__main__":
    main()
