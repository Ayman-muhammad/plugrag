"""Shared model manifest handling for PlugRAG."""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from plugrag.infrastructure.model_provisioning.errors import (
    ModelProvisioningError,
)
from plugrag.infrastructure.model_provisioning.models import (
    ModelSpecification,
    build_model_specifications,
)

if TYPE_CHECKING:
    from plugrag.infrastructure.model_provisioning.provisioner import (
        ProvisionedModel,
    )

DEFAULT_HF_HOME = "./data/model-cache"
MANIFEST_FILENAME = "plugrag-model-manifest.json"
MANIFEST_SCHEMA_VERSION = 1

COMMIT_SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")


def configure_cache_environment() -> tuple[Path, Path]:
    """Configure the shared Hugging Face cache before model imports."""

    hf_home = Path(
        os.environ.get("HF_HOME") or DEFAULT_HF_HOME
    ).expanduser().resolve()

    hub_cache_dir = hf_home / "hub"

    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_CACHE"] = str(hub_cache_dir)

    return hf_home, hub_cache_dir


def load_manifest(path: Path) -> dict[str, Any]:
    """Load and validate the manifest's top-level structure."""

    if not path.is_file():
        raise ModelProvisioningError(
            f"Model manifest does not exist: {path}. "
            "Run model provisioning before starting the API."
        )

    try:
        with path.open("r", encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelProvisioningError(
            f"Unable to read model manifest: {path}"
        ) from exc

    if not isinstance(manifest, dict):
        raise ModelProvisioningError(
            "Model manifest must contain a JSON object."
        )

    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ModelProvisioningError(
            "Unsupported model manifest schema version."
        )

    if not isinstance(manifest.get("models"), dict):
        raise ModelProvisioningError(
            "Model manifest must contain a models object."
        )

    return manifest


def write_manifest(
    path: Path,
    provisioned_models: tuple[ProvisionedModel, ...],
) -> None:
    """Atomically persist successfully verified model revisions."""

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "models": {
            model.name: {
                "repository_id": model.repository_id,
                "revision": model.revision,
            }
            for model in provisioned_models
        },
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            json.dump(
                manifest,
                temporary_file,
                indent=2,
                sort_keys=True,
            )
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, path)

    except OSError as exc:
        raise ModelProvisioningError(
            f"Unable to write model manifest: {path}"
        ) from exc

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def manifest_revision(
    manifest: dict[str, Any],
    specification: ModelSpecification,
) -> str:
    """Resolve and validate one immutable model revision."""

    models = manifest["models"]
    entry = models.get(specification.name)

    if not isinstance(entry, dict):
        raise ModelProvisioningError(
            f"Manifest entry is missing for {specification.name!r}."
        )

    if entry.get("repository_id") != specification.repository_id:
        raise ModelProvisioningError(
            f"Manifest repository does not match current settings "
            f"for {specification.name!r}."
        )

    revision = entry.get("revision")

    if (
        not isinstance(revision, str)
        or not COMMIT_SHA_PATTERN.fullmatch(revision)
    ):
        raise ModelProvisioningError(
            f"Manifest contains an invalid commit SHA "
            f"for {specification.name!r}."
        )

    configured_revision = specification.revision

    if (
        configured_revision is not None
        and COMMIT_SHA_PATTERN.fullmatch(configured_revision)
        and configured_revision != revision
    ):
        raise ModelProvisioningError(
            f"Manifest revision does not match the configured "
            f"commit SHA for {specification.name!r}."
        )

    return revision


def resolve_runtime_settings(settings: Any) -> Any:
    """
    Resolve immutable model revisions and enforce offline API loading.

    The manifest is authoritative for the exact revisions. The API
    must never download missing model assets during startup.
    """

    hf_home, _ = configure_cache_environment()
    manifest_path = hf_home / MANIFEST_FILENAME
    manifest = load_manifest(manifest_path)

    specifications = build_model_specifications(
        embedding_model=settings.embedding_model,
        embedding_revision=settings.embedding_revision,
        tokenizer_model=settings.tokenizer_model,
        tokenizer_revision=settings.tokenizer_revision,
    )

    if settings.app_env == "production":
        for specification in specifications:
            revision = specification.revision

            if (
                revision is None
                or not COMMIT_SHA_PATTERN.fullmatch(revision)
            ):
                raise ModelProvisioningError(
                    f"Production requires an explicitly configured "
                    f"immutable commit SHA for {specification.name!r}."
                )

    revisions = {
        specification.name: manifest_revision(
            manifest,
            specification,
        )
        for specification in specifications
    }

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    return replace(
        settings,
        embedding_revision=revisions["embedding"],
        tokenizer_revision=revisions["tokenizer"],
        embedding_local_files_only=True,
        tokenizer_local_files_only=True,
    )


__all__ = [
    "COMMIT_SHA_PATTERN",
    "DEFAULT_HF_HOME",
    "MANIFEST_FILENAME",
    "MANIFEST_SCHEMA_VERSION",
    "configure_cache_environment",
    "load_manifest",
    "manifest_revision",
    "resolve_runtime_settings",
    "write_manifest",
]
