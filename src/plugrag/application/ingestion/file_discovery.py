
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
    Discover files from a file path or directory.

    Args:
        recursive:
            When True, search all descendant directories.
        include_hidden:
            When False, ignore files and directories whose names
            begin with a dot.
        follow_symlinks:
            When False, symbolic links are ignored. When True,
            symlinked files and directories may be included.

    Results are returned in deterministic, case-insensitive order.
    """

    def __init__(
        self,
        *,
        recursive: bool = True,
        include_hidden: bool = False,
        follow_symlinks: bool = False,
    ) -> None:
        self.recursive = recursive
        self.include_hidden = include_hidden
        self.follow_symlinks = follow_symlinks

    def discover(self, source: str | Path) -> list[Path]:
        """
        Return candidate file paths from a file or directory.

        Raises:
            FileNotFoundError: If the source does not exist.
            ValueError: If the source is neither a file nor directory.
        """
        root = Path(source).expanduser()

        if not root.exists():
            raise FileNotFoundError(f"Ingestion source does not exist: '{root}'.")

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
        pending_directories = [root]
        visited_directories: set[Path] = set()

        while pending_directories:
            current_directory = pending_directories.pop()

            # Resolve directory identity to avoid symlink cycles.
            resolved_directory = current_directory.resolve()

            if resolved_directory in visited_directories:
                continue

            visited_directories.add(resolved_directory)

            try:
                children = sorted(
                    current_directory.iterdir(),
                    key=lambda path: (path.name.casefold(), path.name),
                )
            except PermissionError:
                # A directory that cannot be inspected should not
                # prevent discovery from continuing elsewhere.
                continue

            child_directories: list[Path] = []

            for child in children:
                if not self.include_hidden and child.name.startswith("."):
                    continue

                if child.is_symlink() and not self.follow_symlinks:
                    continue

                try:
                    if child.is_file():
                        discovered.append(child)
                    elif child.is_dir() and self.recursive:
                        child_directories.append(child)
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
