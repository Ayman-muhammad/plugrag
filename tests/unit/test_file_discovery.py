"""Tests for bounded, deterministic file discovery."""

from pathlib import Path

import pytest

from plugrag.application.ingestion import FileDiscovery


def test_discover_returns_single_file(tmp_path: Path) -> None:
    source = tmp_path / "document.txt"
    source.write_text("Hello PlugRAG", encoding="utf-8")

    result = FileDiscovery().discover(source)

    assert result == [source]


def test_discover_returns_sorted_files(tmp_path: Path) -> None:
    (tmp_path / "zebra.txt").write_text("z", encoding="utf-8")
    (tmp_path / "Alpha.txt").write_text("a", encoding="utf-8")
    (tmp_path / "middle.txt").write_text("m", encoding="utf-8")

    result = FileDiscovery().discover(tmp_path)

    assert [path.name for path in result] == [
        "Alpha.txt",
        "middle.txt",
        "zebra.txt",
    ]


def test_discover_recursively_finds_files(tmp_path: Path) -> None:
    nested = tmp_path / "nested" / "deeper"
    nested.mkdir(parents=True)

    root_file = tmp_path / "root.txt"
    nested_file = nested / "nested.txt"

    root_file.write_text("root", encoding="utf-8")
    nested_file.write_text("nested", encoding="utf-8")

    result = FileDiscovery(recursive=True).discover(tmp_path)

    assert root_file in result
    assert nested_file in result


def test_non_recursive_discovery_ignores_nested_files(
    tmp_path: Path,
) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()

    root_file = tmp_path / "root.txt"
    nested_file = nested / "nested.txt"

    root_file.write_text("root", encoding="utf-8")
    nested_file.write_text("nested", encoding="utf-8")

    result = FileDiscovery(recursive=False).discover(tmp_path)

    assert result == [root_file]


def test_hidden_files_are_excluded_by_default(tmp_path: Path) -> None:
    visible = tmp_path / "visible.txt"
    hidden = tmp_path / ".hidden.txt"

    visible.write_text("visible", encoding="utf-8")
    hidden.write_text("hidden", encoding="utf-8")

    result = FileDiscovery().discover(tmp_path)

    assert result == [visible]


def test_hidden_files_can_be_included(tmp_path: Path) -> None:
    visible = tmp_path / "visible.txt"
    hidden = tmp_path / ".hidden.txt"

    visible.write_text("visible", encoding="utf-8")
    hidden.write_text("hidden", encoding="utf-8")

    result = FileDiscovery(include_hidden=True).discover(tmp_path)

    assert visible in result
    assert hidden in result


def test_missing_source_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        FileDiscovery().discover(missing)


def test_source_must_be_a_file_or_directory(tmp_path: Path) -> None:
    result = FileDiscovery().discover(tmp_path)

    assert result == []


def test_discovery_accepts_exact_file_limit(tmp_path: Path) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"

    first.write_text("first", encoding="utf-8")
    second.write_text("second", encoding="utf-8")

    result = FileDiscovery(max_files=2).discover(tmp_path)

    assert result == [first, second]


def test_discovery_rejects_file_count_over_limit(
    tmp_path: Path,
) -> None:
    for name in ("first.txt", "second.txt", "third.txt"):
        (tmp_path / name).write_text(name, encoding="utf-8")

    with pytest.raises(ValueError, match="maximum file count of 2"):
        FileDiscovery(max_files=2).discover(tmp_path)


def test_discovery_accepts_exact_directory_depth(
    tmp_path: Path,
) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()

    source = nested / "document.txt"
    source.write_text("nested", encoding="utf-8")

    result = FileDiscovery(max_depth=1).discover(tmp_path)

    assert result == [source]


def test_discovery_rejects_directory_depth_over_limit(
    tmp_path: Path,
) -> None:
    nested = tmp_path / "nested" / "deeper"
    nested.mkdir(parents=True)

    (nested / "document.txt").write_text(
        "too deep",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="maximum directory depth of 1"):
        FileDiscovery(max_depth=1).discover(tmp_path)


def test_zero_directory_depth_allows_root_files(
    tmp_path: Path,
) -> None:
    root_file = tmp_path / "root.txt"
    root_file.write_text("root", encoding="utf-8")

    result = FileDiscovery(max_depth=0).discover(tmp_path)

    assert result == [root_file]


def test_root_file_is_discovered_with_maximum_file_limit_of_one(
    tmp_path: Path,
) -> None:
    source = tmp_path / "document.txt"
    source.write_text("content", encoding="utf-8")

    result = FileDiscovery(max_files=1).discover(source)

    assert result == [source]


@pytest.mark.parametrize(
    ("argument", "value", "message"),
    [
        ("max_files", 0, "positive integer"),
        ("max_files", -1, "positive integer"),
        ("max_files", True, "positive integer"),
        ("max_files", 1.5, "positive integer"),
        ("max_depth", -1, "non-negative integer"),
        ("max_depth", True, "non-negative integer"),
        ("max_depth", 1.5, "non-negative integer"),
    ],
)
def test_discovery_rejects_invalid_limits(
    argument: str,
    value: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        FileDiscovery(**{argument: value})
