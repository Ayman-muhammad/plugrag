
"""Tests for content-based duplicate detection."""

import pytest

from plugrag.application.ingestion import DuplicateDetector


def test_fingerprint_is_deterministic() -> None:
    detector = DuplicateDetector()

    assert detector.fingerprint("PlugRAG") == detector.fingerprint("PlugRAG")


def test_different_content_has_different_fingerprints() -> None:
    detector = DuplicateDetector()

    assert detector.fingerprint("Document A") != detector.fingerprint("Document B")


def test_check_and_register_identifies_first_occurrence() -> None:
    detector = DuplicateDetector()

    is_duplicate, fingerprint = detector.check_and_register("same content")

    assert is_duplicate is False
    assert detector.has_seen(fingerprint)


def test_check_and_register_identifies_repeated_content() -> None:
    detector = DuplicateDetector()

    first_duplicate, first_fingerprint = detector.check_and_register("same content")
    second_duplicate, second_fingerprint = detector.check_and_register("same content")

    assert first_duplicate is False
    assert second_duplicate is True
    assert first_fingerprint == second_fingerprint
    assert detector.unique_count == 1


def test_register_rejects_empty_fingerprint() -> None:
    detector = DuplicateDetector()

    with pytest.raises(ValueError, match="cannot be empty"):
        detector.register("")


def test_fingerprint_rejects_non_string_content() -> None:
    detector = DuplicateDetector()

    with pytest.raises(TypeError, match="must be a string"):
        detector.fingerprint(123)  # type: ignore[arg-type]
