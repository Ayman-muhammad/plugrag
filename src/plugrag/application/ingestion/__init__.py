"""
Public application-level ingestion components.

This package exposes loader registration, file discovery,
duplicate detection, batch ingestion, and ingestion reporting.

DocumentIndexingService is imported directly from its module to avoid
an eager dependency on the application pipeline package.
"""

from plugrag.application.ingestion.batch_ingestor import (
    BatchIngestor,
    DuplicatePolicy,
)
from plugrag.application.ingestion.default_registry import (
    build_default_loader_registry,
)
from plugrag.application.ingestion.document_indexing_result import (
    DocumentIndexingResult,
    DocumentIndexingStatus,
)
from plugrag.application.ingestion.duplicate_detector import (
    DuplicateDetector,
)
from plugrag.application.ingestion.file_discovery import (
    FileDiscovery,
)
from plugrag.application.ingestion.ingestion_result import (
    BatchIngestionResult,
    FileIngestionResult,
    IngestionStatus,
)
from plugrag.application.ingestion.loader_registry import (
    DocumentLoaderRegistry,
)

__all__ = [
    "BatchIngestionResult",
    "BatchIngestor",
    "DocumentIndexingResult",
    "DocumentIndexingStatus",
    "DocumentLoaderRegistry",
    "DuplicateDetector",
    "DuplicatePolicy",
    "FileDiscovery",
    "FileIngestionResult",
    "IngestionStatus",
    "build_default_loader_registry",
]
