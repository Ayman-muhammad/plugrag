"""
File discovery for document ingestion.

This module is responsible only for locating candidate files.
It does not inspect file formats or load document content.

Keeping discovery separate from ingestion allows the discovery
policy to be tested and changed independently.
"""

from pathlib import Path


class FileDiscovery:
    """
    Discover files from an individual path or directory.

    Args:
        recursive:
            When True, search descendant directories.
        include_hidden:
            When False, ignore files and directories whose names
            begin with a dot.
        follow_symlinks:
            When False, symbolic links are ignored. When True,
            symlinked files and directories may be included.
        max_files:
            Maximum number of candidate files returned by one
            discovery operation. Exceeding this limit raises ValueError.
        max_depth:
            Maximum directory depth below the supplied root.
            The root directory has depth zero. A value of zero
            therefore permits files directly inside the root only.

    Results are returned in deterministic, case-insensitive order.
    Limits reject oversized discovery rather than returning partial
    results.
    """

    DEFAULT_MAX_FILES = 10_000
    DEFAULT_MAX_DEPTH = 32

    def __init__(
        self,
        *,
        recursive: bool = True,
        include_hidden: bool = False,
        follow_symlinks: bool = False,
        max_files: int = DEFAULT_MAX_FILES,
        max_depth: int = DEFAULT_MAX_DEPTH,
    ) -> None:
        self._validate_positive_integer("max_files", max_files)
        self._validate_non_negative_integer("max_depth", max_depth)

        self.recursive = recursive
        self.include_hidden = include_hidden
        self.follow_symlinks = follow_symlinks
        self.max_files = max_files
        self.max_depth = max_depth

    @staticmethod
    def _validate_positive_integer(name: str, value: int) -> None:
        """Validate a positive integer resource limit."""

        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    @staticmethod
    def _validate_non_negative_integer(name: str, value: int) -> None:
        """Validate a non-negative integer resource limit."""

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise ValueError(
                f"{name} must be a non-negative integer."
            )

    def discover(self, source: str | Path) -> list[Path]:
        """
        Return candidate file paths from a file or directory.

        Raises:
            FileNotFoundError:
                If the source does not exist.
            ValueError:
                If the source is invalid or a discovery limit
                would be exceeded.
        """

        root = Path(source).expanduser()

        if not root.exists():
            raise FileNotFoundError(
                f"Ingestion source does not exist: '{root}'."
            )

        if root.is_symlink() and not self.follow_symlinks:
            raise ValueError(
                f"Ingestion source is a symbolic link: '{root}'. "
                "Enable follow_symlinks to allow it."
            )

        if root.is_file():
            return [root]

        if not root.is_dir():
            raise ValueError(
                f"Ingestion source must be a regular file or directory: '{root}'."
            )

        discovered: list[Path] = []
        pending_directories: list[tuple[Path, int]] = [(root, 0)]
        visited_directories: set[Path] = set()

        while pending_directories:
            current_directory, current_depth = pending_directories.pop()

            # Resolve directory identity to avoid symlink cycles.
            try:
                resolved_directory = current_directory.resolve()
            except (OSError, RuntimeError):
                # Ignore directories that cannot be resolved safely.
                continue

            if resolved_directory in visited_directories:
                continue

            visited_directories.add(resolved_directory)

            try:
                children = sorted(
                    current_directory.iterdir(),
                    key=lambda path: (path.name.casefold(), path.name),
                )
            except OSError:
                # A directory that cannot be inspected should not
                # prevent discovery from continuing elsewhere.
                continue

            child_directories: list[tuple[Path, int]] = []

            for child in children:
                if not self.include_hidden and child.name.startswith("."):
                    continue

                try:
                    if child.is_symlink() and not self.follow_symlinks:
                        continue

                    if child.is_file():
                        discovered.append(child)

                        if len(discovered) > self.max_files:
                            raise ValueError(
                                f"Discovery exceeds the maximum file "
                                f"count of {self.max_files}."
                            )

                    elif child.is_dir() and self.recursive:
                        child_depth = current_depth + 1

                        if child_depth > self.max_depth:
                            raise ValueError(
                                f"Discovery exceeds the maximum directory "
                                f"depth of {self.max_depth}."
                            )

                        child_directories.append((child, child_depth))

                except OSError:
                    # Filesystem entries can disappear or become
                    # inaccessible while discovery is running.
                    continue

            # Reverse before extending because pending is a stack.
            # This preserves ascending traversal order.
            pending_directories.extend(reversed(child_directories))

        return sorted(
            discovered,
            key=lambda path: (
                path.as_posix().casefold(),
                path.as_posix(),
            ),
        )
