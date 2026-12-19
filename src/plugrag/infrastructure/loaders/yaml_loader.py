
"""
YAML document loader for PlugRAG.

Each YAML document becomes one normalized domain Document.

Design guarantees:
    - Uses PyYAML SafeLoader; arbitrary Python object construction is disabled.
    - Supports multiple YAML documents in one source file.
    - Preserves nested mappings, sequences, and scalar values.
    - Rejects duplicate mapping keys.
    - Requires mapping keys to be strings for unambiguous JSON output.
    - Converts YAML date and datetime values into ISO 8601 strings.
    - Preserves Unicode characters.
    - Rejects cyclic aliases and values that cannot be represented as JSON.
    - Produces deterministic record-specific document identifiers.
    - Enforces configurable source-file and document-count limits.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

from plugrag.domain.models import Document
from plugrag.infrastructure.loaders._utils import (
    create_document,
    validate_source_file,
)


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """
    Safe YAML loader that rejects duplicate mapping keys.

    Inheriting from SafeLoader preserves PyYAML's safe construction
    rules. The custom mapping constructor adds duplicate-key validation.
    """


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: MappingNode,
    deep: bool = False,
) -> dict[str, Any]:
    """
    Construct a mapping while rejecting duplicate and non-string keys.

    YAML permits more key types than JSON. PlugRAG deliberately requires
    string mapping keys so that normalization remains unambiguous.
    """

    if not isinstance(node, MappingNode):
        raise ConstructorError(
            None,
            None,
            "Expected a YAML mapping node.",
            node.start_mark,
        )

    loader.flatten_mapping(node)

    mapping: dict[str, Any] = {}

    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)

        if not isinstance(key, str):
            raise ConstructorError(
                "While constructing a YAML mapping",
                node.start_mark,
                "Mapping keys must be strings.",
                key_node.start_mark,
            )

        if key in mapping:
            raise ConstructorError(
                "While constructing a YAML mapping",
                node.start_mark,
                f"Duplicate mapping key: {key!r}.",
                key_node.start_mark,
            )

        mapping[key] = loader.construct_object(
            value_node,
            deep=deep,
        )

    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


class YAMLLoader:
    """Extract normalized records from YAML source files."""

    SUPPORTED_EXTENSIONS = (".yaml", ".yml")

    DEFAULT_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024
    DEFAULT_MAX_DOCUMENTS = 10_000

    def __init__(
        self,
        *,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
        max_documents: int = DEFAULT_MAX_DOCUMENTS,
    ) -> None:
        """
        Configure the YAML loader.

        Args:
            max_file_size_bytes: Maximum accepted source-file size.
            max_documents: Maximum number of YAML documents in one file.

        Raises:
            ValueError: If a configuration value is invalid.
        """

        self._validate_positive_limit(
            "max_file_size_bytes",
            max_file_size_bytes,
        )
        self._validate_positive_limit(
            "max_documents",
            max_documents,
        )

        self.max_file_size_bytes = max_file_size_bytes
        self.max_documents = max_documents

    @staticmethod
    def _validate_positive_limit(name: str, value: int) -> None:
        """Ensure a configured resource limit is a positive integer."""

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a positive integer.")

    def load(self, file_path: Path) -> list[Document]:
        """
        Load a YAML file into one Document per YAML document.

        YAML documents are separated by the standard document-start
        marker (---). A single-document file needs no marker.

        Empty documents within a non-empty YAML stream are represented
        as JSON null. A file containing only whitespace is rejected.

        Dates and datetimes recognized by PyYAML are normalized to
        ISO 8601 strings before JSON serialization.

        Args:
            file_path: Path to the YAML source file.

        Returns:
            A list of normalized domain Documents.

        Raises:
            FileNotFoundError: If the source file does not exist.
            ValueError: If YAML is invalid, unsafe, unsupported, or
                exceeds configured resource limits.
        """

        path = validate_source_file(
            file_path,
            self.SUPPORTED_EXTENSIONS,
        )

        self._validate_file_size(path)

        try:
            raw_content = path.read_text(encoding="utf-8-sig")

        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"Unable to read YAML file '{path.name}'. "
                "Ensure the file is readable and UTF-8 encoded."
            ) from exc

        if not raw_content.strip():
            raise ValueError(
                f"YAML file is empty: {path.name}"
            )

        documents: list[Document] = []

        try:
            for document_index, value in enumerate(
                yaml.load_all(
                    raw_content,
                    Loader=_UniqueKeySafeLoader,
                ),
                start=1,
            ):
                if document_index > self.max_documents:
                    raise ValueError(
                        f"YAML file '{path.name}' exceeds the maximum "
                        f"document count of {self.max_documents}."
                    )

                normalized_value = self._normalize_value(
                    value,
                    active_containers=set(),
                    source_name=path.name,
                )

                content = json.dumps(
                    normalized_value,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )

                documents.append(
                    self._create_yaml_document(
                        file_path=path,
                        content=content,
                        document_index=document_index,
                    )
                )

        except yaml.YAMLError as exc:
            problem = getattr(exc, "problem", None) or str(exc)

            mark = getattr(exc, "problem_mark", None)

            if mark is not None:
                location = (
                    f"line {mark.line + 1}, "
                    f"column {mark.column + 1}"
                )
                message = (
                    f"Invalid YAML in '{path.name}' at "
                    f"{location}: {problem}"
                )
            else:
                message = f"Invalid YAML in '{path.name}': {problem}"

            raise ValueError(message) from exc

        except RecursionError as exc:
            raise ValueError(
                f"YAML file '{path.name}' contains excessive nesting "
                "or a recursive structure."
            ) from exc

        except (TypeError, OverflowError) as exc:
            raise ValueError(
                f"Unable to normalize YAML file '{path.name}': {exc}"
            ) from exc

        if not documents:
            raise ValueError(
                f"No YAML documents found in file: {path.name}"
            )

        document_count = len(documents)

        for document in documents:
            document.metadata["document_count"] = document_count

        return documents

    def _validate_file_size(self, path: Path) -> None:
        """Reject source files exceeding the configured size limit."""

        try:
            file_size = path.stat().st_size

        except OSError as exc:
            raise ValueError(
                f"Unable to inspect YAML file '{path.name}'."
            ) from exc

        if file_size > self.max_file_size_bytes:
            raise ValueError(
                f"YAML file '{path.name}' is {file_size} bytes; "
                f"the configured maximum is "
                f"{self.max_file_size_bytes} bytes."
            )

    @classmethod
    def _normalize_value(
        cls,
        value: Any,
        *,
        active_containers: set[int],
        source_name: str,
    ) -> Any:
        """
        Convert a safely constructed YAML value into JSON-compatible data.

        The active-container set detects recursive aliases without
        incorrectly rejecting repeated references to non-cyclic values.
        """

        if value is None or isinstance(value, (str, bool, int)):
            return value

        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(
                    f"YAML file '{source_name}' contains a non-finite "
                    "floating-point value."
                )

            return value

        if isinstance(value, datetime):
            return value.isoformat()

        if isinstance(value, (date, time)):
            return value.isoformat()

        if isinstance(value, list):
            return cls._normalize_container(
                value,
                active_containers=active_containers,
                source_name=source_name,
                container_type=list,
            )

        if isinstance(value, dict):
            return cls._normalize_container(
                value,
                active_containers=active_containers,
                source_name=source_name,
                container_type=dict,
            )

        raise ValueError(
            f"YAML file '{source_name}' contains an unsupported "
            f"value type: {type(value).__name__}."
        )

    @classmethod
    def _normalize_container(
        cls,
        value: list[Any] | dict[str, Any],
        *,
        active_containers: set[int],
        source_name: str,
        container_type: type,
    ) -> list[Any] | dict[str, Any]:
        """Normalize a collection while detecting cyclic references."""

        identity = id(value)

        if identity in active_containers:
            raise ValueError(
                f"YAML file '{source_name}' contains a cyclic alias "
                "that cannot be represented as JSON."
            )

        active_containers.add(identity)

        try:
            if container_type is list:
                return [
                    cls._normalize_value(
                        item,
                        active_containers=active_containers,
                        source_name=source_name,
                    )
                    for item in value
                ]

            return {
                key: cls._normalize_value(
                    item,
                    active_containers=active_containers,
                    source_name=source_name,
                )
                for key, item in value.items()
            }

        finally:
            active_containers.remove(identity)

    @staticmethod
    def _create_yaml_document(
        *,
        file_path: Path,
        content: str,
        document_index: int,
    ) -> Document:
        """Create one domain Document with YAML provenance metadata."""

        document = create_document(
            file_path=file_path,
            content=content,
            format_name="yaml",
            metadata={
                "record_type": "yaml_document",
                "document_index": document_index,
                "yaml_document_index": document_index,
                "root_type": YAMLLoader._root_type_from_json(content),
            },
        )

        document.document_id = (
            f"{document.document_id}_yaml_{document_index}"
        )

        return document

    @staticmethod
    def _root_type_from_json(content: str) -> str:
        """Determine the normalized root value's JSON type."""

        value = json.loads(content)

        if value is None:
            return "null"

        if isinstance(value, bool):
            return "bool"

        if isinstance(value, dict):
            return "dict"

        if isinstance(value, list):
            return "list"

        if isinstance(value, str):
            return "str"

        if isinstance(value, int):
            return "int"

        if isinstance(value, float):
            return "float"

        return type(value).__name__
