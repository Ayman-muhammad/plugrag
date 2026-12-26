"""
Batch document ingestion service.

This application service coordinates:
    1. File discovery.
    2. Loader resolution.
    3. Document extraction.
    4. Metadata standardization.
    5. Content-based duplicate detection.
    6. Per-file error isolation.
    7. Batch reporting.

It deliberately does not implement file-format parsing. That remains
the responsibility of infrastructure document loaders.
"""

from dataclasses import replace
from enum import Enum
from pathlib import Path

from plugrag.application.ingestion.duplicate_detector import (
    DuplicateDetector,
)
from plugrag.application.ingestion.file_discovery import FileDiscovery
from plugrag.application.ingestion.ingestion_result import (
    BatchIngestionResult,
    FileIngestionResult,
    IngestionStatus,
)
from plugrag.application.ingestion.loader_registry import (
    DocumentLoaderRegistry,
)
from plugrag.domain.models import Document


class DuplicatePolicy(str, Enum):
    """Policy applied when extracted content has already been seen."""

    KEEP_ALL = "keep_all"
    SKIP_DUPLICATES = "skip_duplicates"


class BatchIngestor:
    """
    Ingest documents from an individual file or a directory.

    Args:
        registry:
            Registry containing the available document loaders.
        discovery:
            Optional file discovery service.
        duplicate_policy:
            Whether duplicate extracted documents should be retained.

    Duplicate tracking is scoped to a single ingest() invocation.
    Re-running ingestion starts with a clean duplicate-detection state.
    """

    def __init__(
        self,
        registry: DocumentLoaderRegistry,
        *,
        discovery: FileDiscovery | None = None,
        duplicate_policy: DuplicatePolicy = DuplicatePolicy.SKIP_DUPLICATES,
    ) -> None:
        self.registry = registry
        self.discovery = (
            discovery if discovery is not None else FileDiscovery()
        )
        self.duplicate_policy = DuplicatePolicy(duplicate_policy)

    def ingest(self, source: str | Path) -> BatchIngestionResult:
        """
        Ingest a file or directory and return a complete batch report.

        Discovery-level errors, such as a nonexistent root path, are
        raised to the caller. Errors processing individual files are
        captured in their FileIngestionResult and do not stop the batch.
        """
        source_path = Path(source).expanduser()
        discovered_files = self.discovery.discover(source_path)

        duplicate_detector = DuplicateDetector()
        file_results: list[FileIngestionResult] = []

        for file_path in discovered_files:
            result, fingerprints_to_register = self._ingest_file(
                file_path=file_path,
                duplicate_detector=duplicate_detector,
            )

            file_results.append(result)

            # Register fingerprints only after the file has completed
            # successfully. A failed file must not affect later files.
            for fingerprint in fingerprints_to_register:
                duplicate_detector.register(fingerprint)

        return BatchIngestionResult(
            source=source_path,
            files=tuple(file_results),
        )

    def _ingest_file(
        self,
        *,
        file_path: Path,
        duplicate_detector: DuplicateDetector,
    ) -> tuple[FileIngestionResult, tuple[str, ...]]:
        """
        Process one file and return its result plus staged fingerprints.

        Fingerprints are staged locally so a failed file cannot
        accidentally mark content as seen by later files.
        """
        try:
            loader = self.registry.get_loader(file_path)
        except ValueError as error:
            return (
                FileIngestionResult(
                    source_path=file_path,
                    status=IngestionStatus.SKIPPED,
                    reason=str(error),
                ),
                (),
            )

        try:
            extracted_documents = loader.load(file_path)

            if not isinstance(extracted_documents, list):
                raise TypeError(
                    "Document loader must return a list of Document objects."
                )

            if not extracted_documents:
                return (
                    FileIngestionResult(
                        source_path=file_path,
                        status=IngestionStatus.SKIPPED,
                        reason="The loader extracted no documents.",
                    ),
                    (),
                )

            retained_documents: list[Document] = []
            staged_fingerprints: list[str] = []
            staged_fingerprint_set: set[str] = set()
            duplicates_skipped = 0

            for document in extracted_documents:
                if not isinstance(document, Document):
                    raise TypeError(
                        "Document loader returned an invalid item. "
                        "Every item must be a Document instance."
                    )

                fingerprint = DuplicateDetector.fingerprint(document.content)

                is_duplicate = (
                    duplicate_detector.has_seen(fingerprint)
                    or fingerprint in staged_fingerprint_set
                )

                if (
                    self.duplicate_policy is DuplicatePolicy.SKIP_DUPLICATES
                    and is_duplicate
                ):
                    duplicates_skipped += 1
                    continue

                enriched_document = self._enrich_metadata(
                    document=document,
                    source_path=file_path,
                    fingerprint=fingerprint,
                )

                retained_documents.append(enriched_document)

                if not is_duplicate:
                    staged_fingerprint_set.add(fingerprint)
                    staged_fingerprints.append(fingerprint)

            return (
                FileIngestionResult(
                    source_path=file_path,
                    status=IngestionStatus.SUCCESS,
                    documents=tuple(retained_documents),
                    documents_extracted=len(extracted_documents),
                    duplicates_skipped=duplicates_skipped,
                ),
                tuple(staged_fingerprints),
            )

        except Exception as error:  # noqa: BLE001
            # Intentional broad catch at the per-file isolation boundary:
            # third-party and infrastructure loaders can raise different
            # exception types. Record the failure and continue the batch.
            # BaseException subclasses such as KeyboardInterrupt and
            # SystemExit are deliberately not caught.
            return (
                FileIngestionResult(
                    source_path=file_path,
                    status=IngestionStatus.FAILED,
                    error_type=type(error).__name__,
                    error_message=str(error),
                ),
                (),
            )

    @staticmethod
    def _enrich_metadata(
        *,
        document: Document,
        source_path: Path,
        fingerprint: str,
    ) -> Document:
        """
        Return a document with standardized ingestion metadata.

        Existing loader metadata is preserved. The ingestion namespace
        is reserved for fields added by this application service.
        """
        metadata = dict(document.metadata)

        ingestion_metadata = dict(metadata.get("ingestion", {}))
        ingestion_metadata.update(
            {
                "source_path": str(source_path.resolve()),
                "source_name": source_path.name,
                "file_extension": source_path.suffix.lower(),
                "content_sha256": fingerprint,
            }
        )

        metadata["ingestion"] = ingestion_metadata

        return replace(document, metadata=metadata)
