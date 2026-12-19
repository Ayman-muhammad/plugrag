
# Running the PlugRAG Ingestion-to-Chunking Demo

## 1. Purpose

This guide explains how to execute the end-to-end document-processing
demonstration.

The demonstration uses the actual PlugRAG application services and
creates temporary sample files.

It does not modify the repository's persistent data directory.

## 2. Prerequisites

- Python 3.11 or newer.
- An activated project virtual environment.
- PlugRAG installed in editable mode, or the repository's `src`
  directory available through the configured Python path.
- Development dependencies installed.

From the repository root:

    python --version

    python -m pip install -e ".[dev,documents]"

If the project is already installed and its dependencies are available,
reinstallation is not required.

## 3. Execute the demonstration

From the project root:

    python scripts/demo_rag_pipeline.py

The script:

1. Creates a temporary directory.
2. Generates sample TXT, Markdown, JSON, CSV, and unsupported files.
3. Runs batch ingestion.
4. Displays file-level ingestion results.
5. Passes retained documents into batch chunking.
6. Displays document-level chunking results.
7. Displays chunk provenance and content previews.
8. Removes temporary files.

## 4. Expected behavior

The sample collection contains:

- One original text document.
- One exact duplicate of that document.
- One Markdown document.
- One JSON document.
- One CSV file.
- One unsupported binary file.

The original text file is named so that deterministic file discovery
processes it before its duplicate.

Expected high-level behavior:

- The original text file is retained.
- Its exact duplicate is skipped.
- Supported formats are processed by their registered loaders.
- The unsupported binary file is skipped.
- Retained documents are passed to the chunking service.
- The report displays the generated chunks.

Exact document and chunk totals depend on the extraction behavior
of the installed loaders and the configured chunking strategy.

## 5. Verify the integration tests

Run the focused integration tests:

    pytest tests/integration/test_ingestion_to_chunking.py -v

Run the code-quality check:

    python -m ruff check .

Run the complete test suite:

    pytest

## 6. Exit codes

The demonstration uses:

- `0`: Both processing stages completed without reported failures.
- `1`: An execution exception occurred, or either stage reported
  failures.

Skipped files are reported separately and do not automatically
cause a failure exit code.

## 7. Troubleshooting

### ModuleNotFoundError: No module named 'plugrag'

Confirm that the virtual environment is activated and install the
project in editable mode:

    python -m pip install -e ".[dev,documents]"

### Optional document dependency errors

Install the document extras:

    python -m pip install -e ".[documents]"

### Ruff reports an import-order issue

Run:

    python -m ruff check . --fix

Review the changes before accepting them.

### Tests fail

Run the failing test independently with verbose output:

    pytest tests/integration/test_ingestion_to_chunking.py -v

Do not proceed to the next milestone until the failure is understood.

## 8. Data safety

The demonstration uses Python's `TemporaryDirectory`.

Its sample files are automatically removed when the context exits.

The script does not delete, overwrite, or modify user documents in
the repository's `data/` directory.
