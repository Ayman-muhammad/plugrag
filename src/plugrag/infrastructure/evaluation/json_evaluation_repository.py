
"""
JSON-backed evaluation run repository.

This module provides a filesystem infrastructure adapter for the
application-owned EvaluationRepository contract.

Design guarantees:
    - One JSON document per evaluation run.
    - Explicit schema versioning.
    - Complete serialization of successful and failed case results.
    - Strict deserialization and model-level validation.
    - Deterministic run listing.
    - Atomic publication of completed records.
    - No silent overwrites, including concurrent save attempts.
    - Safe, reversible run-ID-to-filename encoding.
    - Consistent validation of externally supplied run IDs.
    - Temporary-file cleanup after failed writes.
    - Unicode scalar validation before UTF-8 serialization.

The adapter uses only the Python standard library.

Atomic publication uses os.link() to create the final directory entry
from a fully written temporary file on the same filesystem. Creating
a hard link fails if the destination already exists, which provides
atomic create-only semantics without replacing an existing run.

The storage filesystem must support hard links. This is supported by
common local filesystems, including NTFS and typical Linux filesystems.
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from plugrag.application.evaluation.evaluation_repository import (
    EvaluationRepository,
)
from plugrag.application.evaluation.evaluation_result import (
    EvaluationCaseResult,
    EvaluationCaseStatus,
    EvaluationDatasetResult,
    RetrievalMetrics,
)
from plugrag.application.evaluation.evaluation_run import EvaluationRun

_SCHEMA_VERSION = 1
_FILE_PREFIX = "run_"
_FILE_SUFFIX = ".json"


class EvaluationRepositoryError(RuntimeError):
    """Base exception for evaluation repository failures."""


class EvaluationRunAlreadyExistsError(EvaluationRepositoryError):
    """Raised when attempting to save a run ID that already exists."""


class EvaluationRunSerializationError(EvaluationRepositoryError):
    """Raised when an evaluation run cannot be serialized or deserialized."""


class JsonEvaluationRepository(EvaluationRepository):
    """
    Persist EvaluationRun objects as versioned JSON documents.

    Args:
        directory:
            Directory in which evaluation run documents are stored.
            The directory is created automatically when necessary.

    Notes:
        Run IDs are encoded using URL-safe Base64 before being used in
        filenames. This preserves supported run IDs without allowing
        path separators or traversal components to influence paths.

        The repository does not silently skip corrupted records.
        Reading or listing a corrupted record raises
        EvaluationRunSerializationError so data integrity problems
        remain visible to the caller.
    """

    def __init__(self, directory: str | Path) -> None:
        if not isinstance(directory, (str, Path)):
            raise TypeError("Repository directory must be a string or Path.")

        if isinstance(directory, str) and not directory.strip():
            raise ValueError("Repository directory cannot be empty.")

        self._directory = Path(directory).expanduser()

        try:
            self._directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise EvaluationRepositoryError(
                f"Could not create evaluation repository directory: "
                f"{self._directory}"
            ) from exc

        if not self._directory.is_dir():
            raise EvaluationRepositoryError(
                f"Evaluation repository path is not a directory: "
                f"{self._directory}"
            )

    @property
    def directory(self) -> Path:
        """Return the configured storage directory."""
        return self._directory

    def save(self, run: EvaluationRun) -> None:
        """
        Persist a new evaluation run without replacing existing records.

        The complete JSON document is written and flushed to a temporary
        file before it is published under its final filename.

        os.link() provides atomic create-only publication: if another
        process has already created the destination, the operation fails
        rather than overwriting that record.
        """
        if not isinstance(run, EvaluationRun):
            raise TypeError("run must be an EvaluationRun.")

        destination = self._path_for_run_id(run.run_id)
        serialized = self._serialize_run(run)

        temporary_path: Path | None = None

        try:
            temporary_path = self._write_temporary_file(serialized)

            try:
                os.link(temporary_path, destination)
            except FileExistsError as exc:
                raise EvaluationRunAlreadyExistsError(
                    f"Evaluation run {run.run_id!r} already exists."
                ) from exc

        except EvaluationRepositoryError:
            raise
        except OSError as exc:
            raise EvaluationRepositoryError(
                f"Could not persist evaluation run {run.run_id!r}."
            ) from exc
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    # The published record remains valid. A leftover
                    # temporary file must not mask the original outcome.
                    pass

    def get(self, run_id: str) -> EvaluationRun | None:
        """
        Retrieve one evaluation run by ID.

        Returns:
            The reconstructed EvaluationRun, or None if no record exists.

        Raises:
            ValueError:
                If the supplied run ID is invalid.
            EvaluationRepositoryError:
                If the record cannot be read.
            EvaluationRunSerializationError:
                If the record is malformed or incompatible.
        """
        normalized_run_id = self._normalize_run_id(run_id)
        path = self._path_for_run_id(normalized_run_id)

        try:
            with path.open("r", encoding="utf-8") as file:
                payload = self._load_json(file)
        except FileNotFoundError:
            return None
        except EvaluationRunSerializationError:
            raise
        except OSError as exc:
            raise EvaluationRepositoryError(
                f"Could not read evaluation run {normalized_run_id!r}."
            ) from exc

        run = self._deserialize_run(payload)

        if run.run_id != normalized_run_id:
            raise EvaluationRunSerializationError(
                "Stored run ID does not match the requested run ID."
            )

        return run

    def list_runs(self) -> tuple[EvaluationRun, ...]:
        """
        Return all persisted runs in deterministic order.

        Runs are ordered by creation timestamp and then run ID.

        Corrupted records are not silently ignored. If a matching JSON
        record cannot be read or validated, this method raises an error.
        """
        try:
            paths = sorted(
                self._directory.glob(f"{_FILE_PREFIX}*{_FILE_SUFFIX}"),
                key=lambda path: path.name,
            )
        except OSError as exc:
            raise EvaluationRepositoryError(
                "Could not enumerate evaluation repository records."
            ) from exc

        runs: list[EvaluationRun] = []

        for path in paths:
            try:
                with path.open("r", encoding="utf-8") as file:
                    payload = self._load_json(file)

                run = self._deserialize_run(payload)

                # Ensure that the document is stored under the filename
                # derived from its own run ID. This detects misplaced
                # records and unexpected filename manipulation.
                expected_path = self._path_for_run_id(run.run_id)

                if expected_path.name != path.name:
                    raise EvaluationRunSerializationError(
                        f"Record filename does not match its run ID: "
                        f"{path.name!r}."
                    )

                runs.append(run)

            except EvaluationRunSerializationError:
                raise
            except OSError as exc:
                raise EvaluationRepositoryError(
                    f"Could not read evaluation record: {path.name!r}."
                ) from exc

        runs.sort(key=lambda run: (run.created_at, run.run_id))

        return tuple(runs)

    def delete(self, run_id: str) -> bool:
        """
        Delete a persisted run.

        Returns:
            True if a record was deleted; False if it did not exist.

        Raises:
            ValueError:
                If the supplied run ID is invalid.
            EvaluationRepositoryError:
                If the record cannot be deleted.
        """
        normalized_run_id = self._normalize_run_id(run_id)
        path = self._path_for_run_id(normalized_run_id)

        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise EvaluationRepositoryError(
                f"Could not delete evaluation run {normalized_run_id!r}."
            ) from exc

    @staticmethod
    def _normalize_run_id(run_id: str) -> str:
        """
        Validate and normalize a run ID supplied to the repository.

        Validation is deliberately performed before UTF-8 encoding.
        Python strings can contain surrogate code points that cannot
        be encoded as valid UTF-8.

        The rules match the EvaluationRun model:
            - The ID must be a string.
            - The normalized ID must not be empty.
            - Control characters are rejected.
            - Unpaired Unicode surrogates are rejected.
            - Leading and trailing whitespace is normalized away.
        """
        if not isinstance(run_id, str):
            raise TypeError("Evaluation run ID must be a string.")

        if any(ord(character) < 32 for character in run_id):
            raise ValueError(
                "Evaluation run ID must not contain control characters."
            )

        for index, character in enumerate(run_id):
            if 0xD800 <= ord(character) <= 0xDFFF:
                raise ValueError(
                    "Evaluation run ID contains an invalid Unicode "
                    f"surrogate at character index {index}."
                )

        normalized_run_id = run_id.strip()

        if not normalized_run_id:
            raise ValueError("Evaluation run ID must be non-empty.")

        return normalized_run_id

    def _path_for_run_id(self, run_id: str) -> Path:
        """
        Convert a validated run ID into a safe deterministic filename.

        URL-safe Base64 is reversible and prevents path traversal because
        the encoded value contains no directory separators.
        """
        normalized_run_id = self._normalize_run_id(run_id)

        encoded_id = base64.urlsafe_b64encode(
            normalized_run_id.encode("utf-8")
        ).decode("ascii").rstrip("=")

        return self._directory / f"{_FILE_PREFIX}{encoded_id}{_FILE_SUFFIX}"

    def _write_temporary_file(self, serialized: str) -> Path:
        """
        Write and fsync a temporary document in the repository directory.

        Keeping the temporary file on the same filesystem is required
        for atomic hard-link publication.
        """
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=".evaluation-",
            suffix=".tmp",
            dir=self._directory,
            text=True,
        )

        temporary_path = Path(temporary_name)

        try:
            with os.fdopen(
                file_descriptor,
                "w",
                encoding="utf-8",
                newline="\n",
            ) as file:
                file.write(serialized)
                file.flush()
                os.fsync(file.fileno())

        except Exception:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        return temporary_path

    @staticmethod
    def _serialize_metrics(metrics: RetrievalMetrics) -> dict[str, float]:
        """Convert a metric model into a JSON-compatible mapping."""
        return {
            "precision": metrics.precision,
            "recall": metrics.recall,
            "reciprocal_rank": metrics.reciprocal_rank,
        }

    @classmethod
    def _validate_json_unicode(cls, value: Any, path: str = "$") -> None:
        """
        Reject surrogate code points throughout the serialized payload.

        Python strings may contain surrogate code points even though
        they are not valid Unicode scalar values. Because JSON output
        uses ensure_ascii=False and UTF-8 file encoding, these values
        must be rejected before writing a temporary file.

        Both mapping keys and values are validated. Lists and tuples are
        traversed recursively so nested configuration and result data
        receive the same protection.
        """
        if isinstance(value, str):
            for index, character in enumerate(value):
                if 0xD800 <= ord(character) <= 0xDFFF:
                    raise EvaluationRunSerializationError(
                        "Evaluation run contains an invalid Unicode "
                        f"surrogate at {path}, character index {index}."
                    )
            return

        if isinstance(value, dict):
            for key, nested_value in value.items():
                cls._validate_json_unicode(key, f"{path}.<key>")
                cls._validate_json_unicode(
                    nested_value,
                    f"{path}.{key}",
                )
            return

        if isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                cls._validate_json_unicode(item, f"{path}[{index}]")

    @classmethod
    def _serialize_run(cls, run: EvaluationRun) -> str:
        """Serialize a complete evaluation run into formatted JSON."""
        result = run.result

        case_results: list[dict[str, Any]] = []

        for case in result.case_results:
            case_results.append(
                {
                    "case_id": case.case_id,
                    "status": case.status.value,
                    "retrieved_chunk_ids": list(case.retrieved_chunk_ids),
                    "metrics": {
                        str(cutoff): cls._serialize_metrics(metric)
                        for cutoff, metric in sorted(case.metrics.items())
                    },
                    "latency_ms": case.latency_ms,
                    "error_type": case.error_type,
                    "error_message": case.error_message,
                }
            )

        payload = {
            "schema_version": _SCHEMA_VERSION,
            "run_id": run.run_id,
            "created_at": run.created_at.isoformat(),
            "configuration": cls._to_json_value(run.configuration),
            "result": {
                "dataset_name": result.dataset_name,
                "case_results": case_results,
                "cutoffs": list(result.cutoffs),
                "aggregate_metrics": {
                    str(cutoff): cls._serialize_metrics(metric)
                    for cutoff, metric in sorted(
                        result.aggregate_metrics.items()
                    )
                },
                "average_latency_ms": result.average_latency_ms,
            },
        }

        try:
            # Validate every string before JSON encoding. This catches
            # invalid values in result models as well as configuration.
            cls._validate_json_unicode(payload)

            return json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
                sort_keys=True,
            ) + "\n"
        except EvaluationRunSerializationError:
            raise
        except (TypeError, ValueError, UnicodeError) as exc:
            raise EvaluationRunSerializationError(
                "Evaluation run contains values that cannot be serialized."
            ) from exc

    @classmethod
    def _deserialize_run(cls, payload: Any) -> EvaluationRun:
        """Validate a JSON document and reconstruct its application model."""
        if not isinstance(payload, dict):
            raise EvaluationRunSerializationError(
                "Evaluation record must contain a JSON object."
            )

        cls._require_exact_keys(
            payload,
            {"schema_version", "run_id", "created_at", "configuration", "result"},
            "evaluation record",
        )

        schema_version = payload["schema_version"]

        if (
            isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
        ):
            raise EvaluationRunSerializationError(
                "Evaluation record schema version must be an integer."
            )

        if schema_version != _SCHEMA_VERSION:
            raise EvaluationRunSerializationError(
                f"Unsupported evaluation record schema version: "
                f"{schema_version!r}."
            )

        try:
            run_id = payload["run_id"]

            if not isinstance(run_id, str):
                raise TypeError("Stored run ID must be a string.")

            timestamp_value = payload["created_at"]

            if not isinstance(timestamp_value, str):
                raise TypeError("Stored timestamp must be a string.")

            created_at = datetime.fromisoformat(timestamp_value)

            configuration = payload["configuration"]

            if not isinstance(configuration, dict):
                raise TypeError("Stored configuration must be a JSON object.")

            result = cls._deserialize_result(payload["result"])

            return EvaluationRun(
                result=result,
                run_id=run_id,
                created_at=created_at,
                configuration=configuration,
            )

        except EvaluationRunSerializationError:
            raise
        except (TypeError, ValueError, KeyError, OverflowError) as exc:
            raise EvaluationRunSerializationError(
                "Evaluation record failed model validation."
            ) from exc

    @classmethod
    def _deserialize_result(cls, payload: Any) -> EvaluationDatasetResult:
        """Reconstruct the complete dataset-level evaluation result."""
        if not isinstance(payload, dict):
            raise TypeError("Stored evaluation result must be an object.")

        cls._require_exact_keys(
            payload,
            {
                "dataset_name",
                "case_results",
                "cutoffs",
                "aggregate_metrics",
                "average_latency_ms",
            },
            "dataset result",
        )

        raw_cases = payload["case_results"]

        if not isinstance(raw_cases, list):
            raise TypeError("Stored case results must be a JSON array.")

        case_results = [
            cls._deserialize_case_result(case_payload)
            for case_payload in raw_cases
        ]

        raw_aggregates = payload["aggregate_metrics"]

        aggregate_metrics = cls._deserialize_metric_mapping(raw_aggregates)

        return EvaluationDatasetResult(
            dataset_name=payload["dataset_name"],
            case_results=tuple(case_results),
            cutoffs=payload["cutoffs"],
            aggregate_metrics=aggregate_metrics,
            average_latency_ms=payload["average_latency_ms"],
        )

    @classmethod
    def _deserialize_case_result(cls, payload: Any) -> EvaluationCaseResult:
        """Reconstruct and validate one evaluation case result."""
        if not isinstance(payload, dict):
            raise TypeError("Stored case result must be a JSON object.")

        cls._require_exact_keys(
            payload,
            {
                "case_id",
                "status",
                "retrieved_chunk_ids",
                "metrics",
                "latency_ms",
                "error_type",
                "error_message",
            },
            "case result",
        )

        status_value = payload["status"]

        if not isinstance(status_value, str):
            raise TypeError("Stored case status must be a string.")

        status = EvaluationCaseStatus(status_value)

        metrics = cls._deserialize_metric_mapping(payload["metrics"])

        return EvaluationCaseResult(
            case_id=payload["case_id"],
            status=status,
            retrieved_chunk_ids=payload["retrieved_chunk_ids"],
            metrics=metrics,
            latency_ms=payload["latency_ms"],
            error_type=payload["error_type"],
            error_message=payload["error_message"],
        )

    @classmethod
    def _deserialize_metric_mapping(
        cls,
        payload: Any,
    ) -> dict[int, RetrievalMetrics]:
        """Reconstruct a cutoff-to-metrics mapping from JSON."""
        if not isinstance(payload, dict):
            raise TypeError("Stored metric collection must be a JSON object.")

        metrics: dict[int, RetrievalMetrics] = {}

        for raw_cutoff, raw_metric in payload.items():
            if not isinstance(raw_cutoff, str):
                raise TypeError("Stored metric cutoff keys must be strings.")

            cutoff = int(raw_cutoff)

            # Reject alternative spellings such as "01", "+1", or
            # whitespace-padded keys. The serialized representation is
            # deliberately canonical.
            if str(cutoff) != raw_cutoff:
                raise ValueError(
                    f"Stored metric cutoff is not canonical: {raw_cutoff!r}."
                )

            if not isinstance(raw_metric, dict):
                raise TypeError("Stored metric values must be JSON objects.")

            cls._require_exact_keys(
                raw_metric,
                {"precision", "recall", "reciprocal_rank"},
                "retrieval metrics",
            )

            metrics[cutoff] = RetrievalMetrics(
                precision=raw_metric["precision"],
                recall=raw_metric["recall"],
                reciprocal_rank=raw_metric["reciprocal_rank"],
            )

        return metrics

    @staticmethod
    def _require_exact_keys(
        payload: dict[str, Any],
        expected: set[str],
        description: str,
    ) -> None:
        """Reject missing or unexpected fields in persisted records."""
        actual = set(payload)

        missing = expected - actual
        unexpected = actual - expected

        if missing or unexpected:
            details: list[str] = []

            if missing:
                details.append(f"missing fields: {sorted(missing)!r}")

            if unexpected:
                details.append(f"unexpected fields: {sorted(unexpected)!r}")

            raise EvaluationRunSerializationError(
                f"Invalid {description}; {'; '.join(details)}."
            )

    @classmethod
    def _to_json_value(cls, value: Any) -> Any:
        """
        Convert immutable configuration structures into JSON containers.

        EvaluationRun already validates the supported value types.
        This conversion only removes MappingProxyType and tuple wrappers.
        """
        if isinstance(value, Mapping):
            return {
                key: cls._to_json_value(nested_value)
                for key, nested_value in value.items()
            }

        if isinstance(value, tuple):
            return [cls._to_json_value(item) for item in value]

        return value

    @staticmethod
    def _load_json(file: Any) -> Any:
        """Load JSON while rejecting duplicate object keys."""

        def reject_duplicate_keys(
            pairs: list[tuple[str, Any]],
        ) -> dict[str, Any]:
            result: dict[str, Any] = {}

            for key, value in pairs:
                if key in result:
                    raise EvaluationRunSerializationError(
                        f"JSON document contains duplicate key {key!r}."
                    )
                result[key] = value

            return result

        try:
            return json.load(
                file,
                object_pairs_hook=reject_duplicate_keys,
            )
        except EvaluationRunSerializationError:
            raise
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
            raise EvaluationRunSerializationError(
                "Evaluation record is not valid JSON."
            ) from exc
