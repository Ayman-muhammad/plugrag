
"""
Document loader registry.

The registry maps supported file extensions to their corresponding
document loader implementations.

It belongs to the application layer because it coordinates access
to infrastructure implementations through the domain interface.

The registry does not extract document content itself.
"""

from pathlib import Path

from plugrag.domain.interfaces import DocumentLoader


class DocumentLoaderRegistry:
    """
    Central registry for document loader implementations.

    Responsibilities:
        1. Register loaders against supported extensions.
        2. Normalize extensions to lowercase.
        3. Prevent accidental duplicate registrations.
        4. Resolve the correct loader for a file path.
        5. Expose registered extensions for inspection.

    Example:
        registry = DocumentLoaderRegistry()

        registry.register(".txt", TextFileLoader())
        registry.register(".pdf", PDFLoader())

        loader = registry.get_loader(Path("research.pdf"))
        documents = loader.load(Path("research.pdf"))
    """

    def __init__(self) -> None:
        # Maps normalized extensions to loader implementations.
        #
        # Example:
        # {
        #     ".txt": TextFileLoader(),
        #     ".pdf": PDFLoader(),
        # }
        self._loaders: dict[str, DocumentLoader] = {}

    def register(
        self,
        extension: str,
        loader: DocumentLoader,
        *,
        replace: bool = False,
    ) -> None:
        """
        Register a loader for a file extension.

        Args:
            extension: Extension such as ".pdf" or ".txt".
            loader: Object implementing the DocumentLoader interface.
            replace: Whether to replace an existing registration.

        Raises:
            ValueError: If the extension is invalid or already registered.
            TypeError: If the loader does not implement load().
        """

        normalized_extension = self._normalize_extension(extension)

        # Protocols provide static structural typing. This explicit
        # check also catches incorrectly configured loaders at runtime.
        load_method = getattr(loader, "load", None)

        if not callable(load_method):
            raise TypeError(
                "Loader must implement a callable load(file_path) method."
            )

        if (
            normalized_extension in self._loaders
            and not replace
        ):
            raise ValueError(
                f"A loader is already registered for "
                f"'{normalized_extension}'. "
                "Use replace=True to replace it."
            )

        self._loaders[normalized_extension] = loader

    def get_loader(self, file_path: str | Path) -> DocumentLoader:
        """
        Resolve the registered loader for a file.

        Args:
            file_path: Path or string identifying the input file.

        Returns:
            The registered loader for the file extension.

        Raises:
            ValueError: If the file has no extension or no loader exists.
        """

        path = Path(file_path)
        extension = path.suffix.lower()

        if not extension:
            raise ValueError(
                f"Cannot determine document format for '{path.name}'. "
                "The file has no extension."
            )

        loader = self._loaders.get(extension)

        if loader is None:
            supported = ", ".join(self.supported_extensions)

            if not supported:
                supported = "<none registered>"

            raise ValueError(
                f"Unsupported document format '{extension}'. "
                f"Currently registered formats: {supported}"
            )

        return loader

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        """
        Return all registered extensions in a predictable order.

        Returning a tuple prevents callers from modifying the registry's
        internal collection.
        """

        return tuple(sorted(self._loaders))

    @staticmethod
    def _normalize_extension(extension: str) -> str:
        """
        Validate and normalize a file extension.

        Examples:
            ".PDF" -> ".pdf"
            "txt"  -> ValueError

        Extensions must begin with a period and must represent a single
        filename extension.
        """

        if not isinstance(extension, str) or not extension.strip():
            raise ValueError("File extension cannot be empty.")

        normalized = extension.strip().lower()

        if (
            not normalized.startswith(".")
            or normalized == "."
            or "/" in normalized
            or "\\" in normalized
        ):
            raise ValueError(
                f"Invalid file extension: '{extension}'. "
                "Expected a format such as '.pdf' or '.txt'."
            )

        return normalized
