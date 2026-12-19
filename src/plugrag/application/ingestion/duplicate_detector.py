
"""
Content-based duplicate detection.

The detector fingerprints extracted document content rather than
filenames. Two different files with identical extracted text will
therefore produce the same fingerprint.

The detector itself does not decide whether duplicates should be
discarded. That policy belongs to the batch ingestion service.
"""

import hashlib


class DuplicateDetector:
    """Generate and track SHA-256 fingerprints for document content."""

    @staticmethod
    def fingerprint(content: str) -> str:
        """
        Return a SHA-256 hexadecimal fingerprint for text content.

        UTF-8 encoding provides a deterministic byte representation.
        No semantic or whitespace normalization is performed.
        """
        if not isinstance(content, str):
            raise TypeError("Document content must be a string.")

        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def __init__(self) -> None:
        self._seen_fingerprints: set[str] = set()

    def has_seen(self, fingerprint: str) -> bool:
        """Return whether a fingerprint has already been registered."""
        return fingerprint in self._seen_fingerprints

    def register(self, fingerprint: str) -> None:
        """Register a fingerprint as seen."""
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise ValueError("Fingerprint cannot be empty.")

        self._seen_fingerprints.add(fingerprint)

    def check_and_register(self, content: str) -> tuple[bool, str]:
        """
        Check content and register its fingerprint.

        Returns:
            A tuple of (is_duplicate, fingerprint).

        A duplicate is still registered implicitly because its
        fingerprint is already present in the detector.
        """
        fingerprint = self.fingerprint(content)
        is_duplicate = self.has_seen(fingerprint)

        if not is_duplicate:
            self.register(fingerprint)

        return is_duplicate, fingerprint

    @property
    def unique_count(self) -> int:
        """Number of unique fingerprints currently registered."""
        return len(self._seen_fingerprints)
