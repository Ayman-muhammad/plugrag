"""Resource-limit tests for the XML loader."""

from pathlib import Path

import pytest

from plugrag.infrastructure.loaders.xml_loader import (
    DEFAULT_MAX_DEPTH,
    DEFAULT_MAX_FILE_SIZE_BYTES,
    XMLLoader,
)


def create_xml(
    path: Path,
    *,
    depth: int = 1,
) -> Path:
    """Generate a well-formed XML document with the requested depth."""

    if depth <= 0:
        raise ValueError("depth must be positive.")

    opening_tags = "".join(
        f"<level{index}>" for index in range(depth)
    )
    closing_tags = "".join(
        f"</level{index}>" for index in reversed(range(depth))
    )

    content = (
        f"{opening_tags}"
        "PlugRAG XML validation content."
        f"{closing_tags}"
    )

    path.write_text(content, encoding="utf-8")
    return path


def test_xml_loader_uses_bounded_default_limits() -> None:
    loader = XMLLoader()

    assert loader.max_file_size_bytes == DEFAULT_MAX_FILE_SIZE_BYTES
    assert loader.max_depth == DEFAULT_MAX_DEPTH


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("max_file_size_bytes", 0),
        ("max_file_size_bytes", -1),
        ("max_file_size_bytes", True),
        ("max_file_size_bytes", 1.5),
        ("max_depth", 0),
        ("max_depth", -1),
        ("max_depth", True),
        ("max_depth", 1.5),
    ],
)
def test_xml_loader_rejects_invalid_resource_limits(
    argument: str,
    value: float,
) -> None:
    with pytest.raises(ValueError):
        XMLLoader(**{argument: value})


def test_xml_loader_accepts_custom_resource_limits(
    tmp_path: Path,
) -> None:
    path = create_xml(
        tmp_path / "custom_limits.xml",
        depth=3,
    )

    loader = XMLLoader(
        max_file_size_bytes=1024 * 1024,
        max_depth=3,
    )

    documents = loader.load(path)

    assert len(documents) == 1
    assert "PlugRAG XML validation content." in documents[0].content
    assert documents[0].metadata["root_element"] == "level0"


def test_xml_loader_rejects_file_exceeding_size_limit(
    tmp_path: Path,
) -> None:
    path = create_xml(tmp_path / "large.xml")

    with pytest.raises(ValueError, match="maximum allowed size"):
        XMLLoader(max_file_size_bytes=1).load(path)


def test_xml_loader_accepts_file_at_exact_size_limit(
    tmp_path: Path,
) -> None:
    path = create_xml(tmp_path / "exact_size.xml")

    file_size = path.stat().st_size

    documents = XMLLoader(
        max_file_size_bytes=file_size,
    ).load(path)

    assert len(documents) == 1
    assert "PlugRAG XML validation content." in documents[0].content


def test_xml_loader_rejects_excessive_nesting_depth(
    tmp_path: Path,
) -> None:
    path = create_xml(
        tmp_path / "too_deep.xml",
        depth=4,
    )

    with pytest.raises(ValueError, match="maximum nesting depth"):
        XMLLoader(max_depth=3).load(path)


def test_xml_loader_accepts_exact_nesting_depth_limit(
    tmp_path: Path,
) -> None:
    path = create_xml(
        tmp_path / "at_depth_limit.xml",
        depth=3,
    )

    documents = XMLLoader(max_depth=3).load(path)

    assert len(documents) == 1
    assert documents[0].metadata["root_element"] == "level0"
    assert "PlugRAG XML validation content." in documents[0].content


def test_xml_loader_rejects_one_level_over_depth_limit(
    tmp_path: Path,
) -> None:
    path = create_xml(
        tmp_path / "one_level_over.xml",
        depth=4,
    )

    with pytest.raises(ValueError, match="maximum nesting depth of 3"):
        XMLLoader(max_depth=3).load(path)
