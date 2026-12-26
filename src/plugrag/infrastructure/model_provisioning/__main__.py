"""Command-line interface for explicit PlugRAG model provisioning."""

from __future__ import annotations

import argparse
import gc
import os
import sys
from dataclasses import replace
from pathlib import Path

from plugrag.infrastructure.model_provisioning.manifest import (
    COMMIT_SHA_PATTERN,
    DEFAULT_HF_HOME,
    MANIFEST_FILENAME,
    configure_cache_environment,
    load_manifest,
    manifest_revision,
    write_manifest,
)
from plugrag.infrastructure.model_provisioning.models import (
    ModelSpecification,
    build_model_specifications,
)

# Configure the cache before importing Hugging Face-dependent modules.
_HF_HOME, _HUB_CACHE_DIR = configure_cache_environment()

from plugrag.config.settings import Settings
from plugrag.infrastructure.model_provisioning.errors import (
    ModelProvisioningError,
)
from plugrag.infrastructure.model_provisioning.provisioner import (
    ModelProvisioner,
    ProvisionedModel,
)

# Compatibility aliases retained for existing tests and callers.
_DEFAULT_HF_HOME = DEFAULT_HF_HOME
_MANIFEST_FILENAME = MANIFEST_FILENAME
_MANIFEST_SCHEMA_VERSION = 1
_COMMIT_SHA_PATTERN = COMMIT_SHA_PATTERN
_configure_cache_environment = configure_cache_environment
_load_manifest = load_manifest
_write_manifest = write_manifest
_manifest_revision = manifest_revision


def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Provision or verify PlugRAG's Hugging Face embedding "
            "and tokenizer assets."
        )
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Verify the existing model manifest, cached snapshots, "
            "and actual offline model loading without downloading."
        ),
    )

    return parser


def _validate_production_revisions(
    specifications: tuple[ModelSpecification, ...],
) -> None:
    """Require immutable model revisions in production."""

    for specification in specifications:
        revision = specification.revision

        if (
            revision is None
            or not COMMIT_SHA_PATTERN.fullmatch(revision)
        ):
            raise ModelProvisioningError(
                f"Production requires an immutable 40-character "
                f"commit SHA for {specification.name!r}. "
                f"Configure its revision explicitly."
            )


def _load_manifest(path: Path) -> dict:
    """Load and validate the provisioning manifest structure."""

    return load_manifest(path)


def _write_manifest(
    path: Path,
    provisioned_models: tuple[ProvisionedModel, ...],
) -> None:
    """Atomically write resolved model revisions to the manifest."""

    write_manifest(path, provisioned_models)


def _manifest_revision(
    manifest: dict,
    specification: ModelSpecification,
) -> str:
    """Resolve and validate one model's recorded manifest revision."""

    return manifest_revision(manifest, specification)


def _provision_models(
    provisioner: ModelProvisioner,
    specifications: tuple[ModelSpecification, ...],
    manifest_path: Path,
    settings: Settings | None = None,
) -> tuple[ProvisionedModel, ...]:
    """
    Download both model snapshots and verify their actual offline loading.

    The manifest is deliberately not written until both models pass
    runtime verification. A failed verification therefore preserves
    any previously valid manifest.
    """

    runtime_settings = settings or Settings.from_env()

    # Complete all downloads before attempting runtime verification.
    provisioned_models = tuple(
        provisioner.provision(specification)
        for specification in specifications
    )

    # Both models must load successfully using local files only.
    _verify_runtime_loadability(
        runtime_settings,
        provisioned_models,
    )

    # Persist only after successful verification of both models.
    _write_manifest(
        manifest_path,
        provisioned_models,
    )

    return provisioned_models


def _check_models(
    provisioner: ModelProvisioner,
    specifications: tuple[ModelSpecification, ...],
    manifest_path: Path,
) -> tuple[ProvisionedModel, ...]:
    """Verify manifest entries and cached snapshots without downloading."""

    manifest = _load_manifest(manifest_path)

    verified_models: list[ProvisionedModel] = []

    for specification in specifications:
        revision = _manifest_revision(manifest, specification)

        pinned_specification = replace(
            specification,
            revision=revision,
        )

        verified_models.append(
            provisioner.check(pinned_specification)
        )

    return tuple(verified_models)


def _verify_runtime_loadability(
    settings: Settings,
    provisioned_models: tuple[ProvisionedModel, ...],
) -> None:
    """
    Verify both configured models can load from the local cache.

    This function reuses PlugRAG's existing infrastructure adapters.
    Both receive local_files_only=True, preventing network downloads.
    """

    models_by_name = {
        model.name: model
        for model in provisioned_models
    }

    embedding_model = models_by_name.get("embedding")
    tokenizer_model = models_by_name.get("tokenizer")

    if embedding_model is None or tokenizer_model is None:
        raise ModelProvisioningError(
            "Runtime verification requires both embedding and "
            "tokenizer model specifications."
        )

    if (
        not COMMIT_SHA_PATTERN.fullmatch(embedding_model.revision)
        or not COMMIT_SHA_PATTERN.fullmatch(tokenizer_model.revision)
    ):
        raise ModelProvisioningError(
            "Runtime verification requires immutable model revisions."
        )

    # Set offline flags before importing Transformers and
    # Sentence Transformers. Explicit local_files_only=True is also
    # passed to both adapters.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    embedder = None
    token_counter = None

    try:
        from plugrag.infrastructure.embeddings.sentence_transformer import (
            SentenceTransformerEmbedder,
        )
        from plugrag.infrastructure.tokenizers.huggingface_token_counter import (
            HuggingFaceTokenCounter,
        )

        print("Verifying embedding model offline...")

        embedder = SentenceTransformerEmbedder(
            model_name=embedding_model.repository_id,
            device=settings.embedding_device,
            revision=embedding_model.revision,
            local_files_only=True,
        )

        embedding_dimension = embedder.embedding_dimension

        if (
            isinstance(embedding_dimension, bool)
            or not isinstance(embedding_dimension, int)
            or embedding_dimension <= 0
        ):
            raise ModelProvisioningError(
                "Embedding model reported an invalid output dimension."
            )

        print(
            "Embedding model loaded successfully. "
            f"Dimension: {embedding_dimension}"
        )

        print("Verifying tokenizer offline...")

        token_counter = HuggingFaceTokenCounter(
            model_name=tokenizer_model.repository_id,
            revision=tokenizer_model.revision,
            local_files_only=True,
        )

        if not token_counter.counter_id.endswith(
            f":{tokenizer_model.revision}"
        ):
            raise ModelProvisioningError(
                "Loaded tokenizer revision does not match "
                "the manifest revision."
            )

        smoke_test = token_counter.count_tokens(
            "PlugRAG offline model verification."
        )

        if not smoke_test.is_exact or smoke_test.count <= 0:
            raise ModelProvisioningError(
                "Tokenizer failed its exact token-counting smoke test."
            )

        print(
            "Tokenizer loaded successfully. "
            f"Identity: {token_counter.counter_id}"
        )

        print("Both models passed runtime offline verification.")

    except ModelProvisioningError:
        raise
    except Exception as exc:
        raise ModelProvisioningError(
            "Runtime offline model verification failed. "
            "Check the model cache, configured revisions, and "
            "installed model dependencies."
        ) from exc

    finally:
        # Release references to model resources before the process exits.
        token_counter = None
        embedder = None
        gc.collect()


def _print_results(
    models: tuple[ProvisionedModel, ...],
    *,
    check_only: bool,
) -> None:
    """Print the result of provisioning or offline verification."""

    operation = "Verified" if check_only else "Provisioned"

    for model in models:
        print(f"{operation}: {model.name}")
        print(f"  Repository: {model.repository_id}")
        print(f"  Revision:   {model.revision}")
        print(f"  Snapshot:   {model.snapshot_path}")

    if check_only:
        print(
            "All model snapshots and runtime offline checks "
            "passed successfully."
        )
    else:
        print(
            "Model provisioning and runtime offline verification "
            "completed successfully."
        )


def main(argv: list[str] | None = None) -> int:
    """Run the model provisioning command."""

    parser = _build_parser()
    arguments = parser.parse_args(argv)

    try:
        settings = Settings.from_env()

        specifications = build_model_specifications(
            embedding_model=settings.embedding_model,
            embedding_revision=settings.embedding_revision,
            tokenizer_model=settings.tokenizer_model,
            tokenizer_revision=settings.tokenizer_revision,
        )

        if settings.app_env == "production":
            _validate_production_revisions(specifications)

        provisioner = ModelProvisioner(
            hub_cache_dir=_HUB_CACHE_DIR,
        )

        manifest_path = _HF_HOME / _MANIFEST_FILENAME

        if arguments.check:
            models = _check_models(
                provisioner,
                specifications,
                manifest_path,
            )

            _verify_runtime_loadability(
                settings,
                models,
            )
        else:
            models = _provision_models(
                provisioner,
                specifications,
                manifest_path,
                settings,
            )

        _print_results(
            models,
            check_only=arguments.check,
        )

        return 0

    except (ModelProvisioningError, ValueError, OSError) as exc:
        print(f"Model provisioning error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
