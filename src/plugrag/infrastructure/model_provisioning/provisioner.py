"""Explicit provisioning and verification of Hugging Face model snapshots."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from huggingface_hub import snapshot_download

from plugrag.infrastructure.model_provisioning.errors import (
    ModelProvisioningError,
)
from plugrag.infrastructure.model_provisioning.models import (
    ModelSpecification,
)

_COMMIT_SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")


class SnapshotDownloader(Protocol):
    """Contract for downloading Hugging Face repository snapshots."""

    def __call__(
        self,
        *,
        repo_id: str,
        revision: str | None,
        cache_dir: str | Path,
        allow_patterns: list[str] | None,
        ignore_patterns: list[str] | None,
    ) -> str | Path:
        """Download a snapshot and return its local directory."""


@dataclass(frozen=True, slots=True)
class ProvisionedModel:
    """Verified location and immutable revision of a model snapshot."""

    name: str
    repository_id: str
    revision: str
    snapshot_path: Path


class ModelProvisioner:
    """Provision and verify snapshots in the Hugging Face Hub cache."""

    def __init__(
        self,
        *,
        hub_cache_dir: Path,
        downloader: SnapshotDownloader | None = None,
    ) -> None:
        if not isinstance(hub_cache_dir, Path):
            raise TypeError("hub_cache_dir must be a Path.")

        if not str(hub_cache_dir).strip():
            raise ValueError("hub_cache_dir must not be empty.")

        if downloader is not None and not callable(downloader):
            raise TypeError("downloader must be callable.")

        self.hub_cache_dir = hub_cache_dir.expanduser().resolve()
        self.downloader = (
            snapshot_download if downloader is None else downloader
        )

    def provision(
        self,
        specification: ModelSpecification,
    ) -> ProvisionedModel:
        """Download and verify one model snapshot."""

        self._validate_specification(specification)

        try:
            snapshot_path = Path(
                self.downloader(
                    repo_id=specification.repository_id,
                    revision=specification.revision,
                    cache_dir=self.hub_cache_dir,
                    allow_patterns=(
                        list(specification.allow_patterns)
                        if specification.allow_patterns is not None
                        else None
                    ),
                    ignore_patterns=(
                        list(specification.ignore_patterns)
                        if specification.ignore_patterns is not None
                        else None
                    ),
                )
            ).resolve()

            self._verify_snapshot(snapshot_path)

            resolved_revision = self._resolve_revision(snapshot_path)

            if (
                specification.revision is not None
                and _COMMIT_SHA_PATTERN.fullmatch(
                    specification.revision
                )
                and specification.revision != resolved_revision
            ):
                raise ModelProvisioningError(
                    f"Resolved revision for {specification.name!r} "
                    "does not match the configured commit SHA."
                )

            return ProvisionedModel(
                name=specification.name,
                repository_id=specification.repository_id,
                revision=resolved_revision,
                snapshot_path=snapshot_path,
            )

        except ModelProvisioningError:
            raise
        except Exception as exc:
            raise ModelProvisioningError(
                f"Unable to provision model {specification.name!r}."
            ) from exc

    def check(
        self,
        specification: ModelSpecification,
    ) -> ProvisionedModel:
        """Verify an existing immutable snapshot without downloading."""

        self._validate_specification(specification)

        revision = specification.revision

        if (
            revision is None
            or not _COMMIT_SHA_PATTERN.fullmatch(revision)
        ):
            raise ModelProvisioningError(
                f"Offline verification requires an immutable commit SHA "
                f"for {specification.name!r}."
            )

        snapshot_path = (
            self.hub_cache_dir
            / f"models--{specification.repository_id.replace('/', '--')}"
            / "snapshots"
            / revision
        )

        try:
            snapshot_path = snapshot_path.resolve(strict=True)
            self._verify_snapshot(snapshot_path)

            resolved_revision = self._resolve_revision(snapshot_path)

            if resolved_revision != revision:
                raise ModelProvisioningError(
                    f"Cached revision for {specification.name!r} "
                    "does not match the requested commit SHA."
                )

            return ProvisionedModel(
                name=specification.name,
                repository_id=specification.repository_id,
                revision=resolved_revision,
                snapshot_path=snapshot_path,
            )

        except ModelProvisioningError:
            raise
        except Exception as exc:
            raise ModelProvisioningError(
                f"Model snapshot for {specification.name!r} "
                "is unavailable or invalid in the local cache."
            ) from exc

    @staticmethod
    def _validate_specification(
        specification: ModelSpecification,
    ) -> None:
        if not isinstance(specification, ModelSpecification):
            raise TypeError(
                "specification must be a ModelSpecification."
            )

    @staticmethod
    def _verify_snapshot(snapshot_path: Path) -> None:
        if not snapshot_path.is_dir():
            raise ModelProvisioningError(
                f"Model snapshot directory does not exist: {snapshot_path}"
            )

        if snapshot_path.is_symlink():
            raise ModelProvisioningError(
                "Model snapshot directory must not be a symlink."
            )

        files = list(snapshot_path.rglob("*"))

        if not files:
            raise ModelProvisioningError(
                f"Model snapshot is empty: {snapshot_path}"
            )

        regular_files = [
            path for path in files if path.is_file()
        ]

        if not regular_files:
            raise ModelProvisioningError(
                f"Model snapshot contains no files: {snapshot_path}"
            )

        for path in files:
            if path.is_symlink() and not path.exists():
                raise ModelProvisioningError(
                    f"Model snapshot contains a broken symlink: {path}"
                )

        for path in regular_files:
            if path.stat().st_size <= 0:
                raise ModelProvisioningError(
                    f"Model snapshot contains an empty file: {path}"
                )

    @staticmethod
    def _resolve_revision(snapshot_path: Path) -> str:
        revision = snapshot_path.name

        if not _COMMIT_SHA_PATTERN.fullmatch(revision):
            raise ModelProvisioningError(
                "Model snapshot directory does not identify "
                "an immutable 40-character commit SHA."
            )

        return revision
