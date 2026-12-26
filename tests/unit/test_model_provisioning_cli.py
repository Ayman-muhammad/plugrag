"""Unit tests for PlugRAG's model provisioning CLI."""

from __future__ import annotations

import json
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

cli = import_module("plugrag.infrastructure.model_provisioning.__main__")

embedding_module = import_module(
    "plugrag.infrastructure.embeddings.sentence_transformer"
)
tokenizer_module = import_module(
    "plugrag.infrastructure.tokenizers.huggingface_token_counter"
)

ModelProvisioningError = cli.ModelProvisioningError
ModelSpecification = cli.ModelSpecification
ProvisionedModel = cli.ProvisionedModel

VALID_SHA = "a" * 40
OTHER_SHA = "b" * 40


@pytest.fixture
def specifications():
    """Return representative model specifications."""
    return (
        ModelSpecification(
            name="embedding",
            repository_id="BAAI/bge-small-en-v1.5",
            revision=None,
        ),
        ModelSpecification(
            name="tokenizer",
            repository_id="Qwen/Qwen2.5-0.5B",
            revision=None,
            allow_patterns=("*.json", "*.txt"),
        ),
    )


@pytest.fixture
def provisioned_models(tmp_path):
    """Return representative provisioned model results."""
    embedding_path = tmp_path / "embedding"
    tokenizer_path = tmp_path / "tokenizer"

    embedding_path.mkdir()
    tokenizer_path.mkdir()

    return (
        ProvisionedModel(
            name="embedding",
            repository_id="BAAI/bge-small-en-v1.5",
            revision=VALID_SHA,
            snapshot_path=embedding_path,
        ),
        ProvisionedModel(
            name="tokenizer",
            repository_id="Qwen/Qwen2.5-0.5B",
            revision=OTHER_SHA,
            snapshot_path=tokenizer_path,
        ),
    )


@pytest.fixture
def runtime_settings():
    """Return settings required by offline runtime verification."""
    return SimpleNamespace(
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_device=None,
        tokenizer_model="Qwen/Qwen2.5-0.5B",
    )


def test_production_requires_immutable_revisions():
    """Production rejects unspecified model revisions."""
    specification = ModelSpecification(
        name="embedding",
        repository_id="BAAI/bge-small-en-v1.5",
        revision=None,
    )

    with pytest.raises(ModelProvisioningError, match="immutable"):
        cli._validate_production_revisions((specification,))


def test_production_rejects_mutable_revision():
    """Production rejects branch and tag names."""
    specification = ModelSpecification(
        name="embedding",
        repository_id="BAAI/bge-small-en-v1.5",
        revision="main",
    )

    with pytest.raises(ModelProvisioningError, match="immutable"):
        cli._validate_production_revisions((specification,))


def test_production_accepts_commit_sha():
    """Production accepts a valid immutable SHA."""
    specification = ModelSpecification(
        name="embedding",
        repository_id="BAAI/bge-small-en-v1.5",
        revision=VALID_SHA,
    )

    cli._validate_production_revisions((specification,))


def test_write_manifest_creates_expected_structure(
    tmp_path,
    provisioned_models,
):
    """Manifest records repository IDs and resolved revisions."""
    manifest_path = tmp_path / "model-cache" / "manifest.json"

    cli._write_manifest(manifest_path, provisioned_models)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["schema_version"] == 1
    assert manifest["models"]["embedding"] == {
        "repository_id": "BAAI/bge-small-en-v1.5",
        "revision": VALID_SHA,
    }
    assert manifest["models"]["tokenizer"] == {
        "repository_id": "Qwen/Qwen2.5-0.5B",
        "revision": OTHER_SHA,
    }


def test_write_manifest_replaces_existing_file(
    tmp_path,
    provisioned_models,
):
    """Manifest updates replace existing content."""
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text('{"old": true}', encoding="utf-8")

    cli._write_manifest(manifest_path, provisioned_models)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert "old" not in manifest
    assert "models" in manifest


def test_load_manifest_rejects_missing_file(tmp_path):
    """A missing manifest raises a provisioning error."""
    with pytest.raises(ModelProvisioningError, match="does not exist"):
        cli._load_manifest(tmp_path / "missing.json")


def test_load_manifest_rejects_invalid_json(tmp_path):
    """Malformed JSON raises a provisioning error."""
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(ModelProvisioningError, match="Unable to read"):
        cli._load_manifest(manifest_path)


@pytest.mark.parametrize(
    "content",
    [
        [],
        "not-an-object",
        {"schema_version": 99, "models": {}},
        {"schema_version": 1, "models": []},
    ],
)
def test_load_manifest_rejects_invalid_structure(tmp_path, content):
    """Invalid manifest structures are rejected."""
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(content), encoding="utf-8")

    with pytest.raises(ModelProvisioningError):
        cli._load_manifest(manifest_path)


def test_manifest_revision_returns_valid_sha(specifications):
    """A matching manifest entry returns its immutable revision."""
    specification = specifications[0]
    manifest = {
        "models": {
            "embedding": {
                "repository_id": specification.repository_id,
                "revision": VALID_SHA,
            }
        }
    }

    assert cli._manifest_revision(manifest, specification) == VALID_SHA


def test_manifest_revision_rejects_missing_model(specifications):
    """Every configured model must have a manifest entry."""
    with pytest.raises(ModelProvisioningError, match="missing"):
        cli._manifest_revision({"models": {}}, specifications[0])


def test_manifest_revision_rejects_repository_mismatch(specifications):
    """Manifest repositories must match current settings."""
    manifest = {
        "models": {
            "embedding": {
                "repository_id": "another/model",
                "revision": VALID_SHA,
            }
        }
    }

    with pytest.raises(ModelProvisioningError, match="repository"):
        cli._manifest_revision(manifest, specifications[0])


@pytest.mark.parametrize(
    "revision",
    [None, "", "main", "not-a-sha", "a" * 39, "A" * 40],
)
def test_manifest_revision_rejects_invalid_sha(specifications, revision):
    """Manifest revisions must be valid lowercase commit SHAs."""
    specification = specifications[0]
    manifest = {
        "models": {
            "embedding": {
                "repository_id": specification.repository_id,
                "revision": revision,
            }
        }
    }

    with pytest.raises(ModelProvisioningError, match="invalid commit SHA"):
        cli._manifest_revision(manifest, specification)


def test_manifest_revision_rejects_configured_sha_mismatch():
    """An explicitly configured SHA must match the manifest."""
    specification = ModelSpecification(
        name="embedding",
        repository_id="BAAI/bge-small-en-v1.5",
        revision=VALID_SHA,
    )
    manifest = {
        "models": {
            "embedding": {
                "repository_id": specification.repository_id,
                "revision": OTHER_SHA,
            }
        }
    }

    with pytest.raises(ModelProvisioningError, match="does not match"):
        cli._manifest_revision(manifest, specification)


def test_provision_models_persists_manifest(
    tmp_path,
    specifications,
    provisioned_models,
    monkeypatch,
):
    """Provisioning verifies runtime loadability before writing its manifest."""
    provisioner = MagicMock()
    provisioner.provision.side_effect = provisioned_models
    manifest_path = tmp_path / "manifest.json"
    runtime_verifier = MagicMock()

    monkeypatch.setattr(
        cli,
        "_verify_runtime_loadability",
        runtime_verifier,
    )

    result = cli._provision_models(
        provisioner,
        specifications,
        manifest_path,
    )

    assert result == provisioned_models
    assert provisioner.provision.call_count == 2
    runtime_verifier.assert_called_once()
    assert runtime_verifier.call_args.args[1] == provisioned_models
    assert manifest_path.is_file()


def test_check_models_uses_manifest_revisions(
    tmp_path,
    specifications,
    provisioned_models,
):
    """Offline checks use immutable revisions from the manifest."""
    manifest_path = tmp_path / "manifest.json"
    cli._write_manifest(manifest_path, provisioned_models)

    provisioner = MagicMock()
    provisioner.check.side_effect = provisioned_models

    result = cli._check_models(
        provisioner,
        specifications,
        manifest_path,
    )

    assert result == provisioned_models
    assert provisioner.check.call_count == 2
    assert provisioner.provision.call_count == 0

    checked = [
        call.args[0]
        for call in provisioner.check.call_args_list
    ]

    assert checked[0].revision == VALID_SHA
    assert checked[1].revision == OTHER_SHA


def test_runtime_loadability_verifies_both_models_offline(
    monkeypatch,
    provisioned_models,
    runtime_settings,
):
    """Both adapters load their manifest-pinned revisions locally."""
    embedder = MagicMock()
    embedder.embedding_dimension = 384

    token_counter = MagicMock()
    token_counter.counter_id = f"mock:{OTHER_SHA}"
    token_counter.count_tokens.return_value = SimpleNamespace(
        count=7,
        is_exact=True,
    )

    embedding_class = MagicMock(return_value=embedder)
    tokenizer_class = MagicMock(return_value=token_counter)

    monkeypatch.setattr(
        embedding_module,
        "SentenceTransformerEmbedder",
        embedding_class,
    )
    monkeypatch.setattr(
        tokenizer_module,
        "HuggingFaceTokenCounter",
        tokenizer_class,
    )

    cli._verify_runtime_loadability(
        runtime_settings,
        provisioned_models,
    )

    embedding_class.assert_called_once_with(
        model_name="BAAI/bge-small-en-v1.5",
        device=None,
        revision=VALID_SHA,
        local_files_only=True,
    )

    tokenizer_class.assert_called_once_with(
        model_name="Qwen/Qwen2.5-0.5B",
        revision=OTHER_SHA,
        local_files_only=True,
    )

    token_counter.count_tokens.assert_called_once_with(
        "PlugRAG offline model verification."
    )


def test_runtime_loadability_reports_embedding_load_failure(
    monkeypatch,
    provisioned_models,
    runtime_settings,
):
    """Embedding model loading failures become provisioning errors."""
    embedder_class = MagicMock(
        side_effect=RuntimeError("Embedding model unavailable.")
    )

    monkeypatch.setattr(
        embedding_module,
        "SentenceTransformerEmbedder",
        embedder_class,
    )

    with pytest.raises(
        ModelProvisioningError,
        match="Runtime offline model verification failed",
    ):
        cli._verify_runtime_loadability(
            runtime_settings,
            provisioned_models,
        )

    embedder_class.assert_called_once()


def test_runtime_loadability_reports_tokenizer_load_failure(
    monkeypatch,
    provisioned_models,
    runtime_settings,
):
    """Tokenizer loading failures become provisioning errors."""
    embedder = MagicMock()
    embedder.embedding_dimension = 384

    monkeypatch.setattr(
        embedding_module,
        "SentenceTransformerEmbedder",
        MagicMock(return_value=embedder),
    )

    tokenizer_class = MagicMock(
        side_effect=RuntimeError("Tokenizer unavailable.")
    )
    monkeypatch.setattr(
        tokenizer_module,
        "HuggingFaceTokenCounter",
        tokenizer_class,
    )

    with pytest.raises(
        ModelProvisioningError,
        match="Runtime offline model verification failed",
    ):
        cli._verify_runtime_loadability(
            runtime_settings,
            provisioned_models,
        )

    tokenizer_class.assert_called_once()


def test_runtime_loadability_rejects_non_exact_tokenizer(
    monkeypatch,
    provisioned_models,
    runtime_settings,
):
    """Runtime verification requires exact tokenizer counts."""
    embedder = MagicMock()
    embedder.embedding_dimension = 384

    token_counter = MagicMock()
    token_counter.counter_id = f"mock:{OTHER_SHA}"
    token_counter.count_tokens.return_value = SimpleNamespace(
        count=7,
        is_exact=False,
    )

    monkeypatch.setattr(
        embedding_module,
        "SentenceTransformerEmbedder",
        MagicMock(return_value=embedder),
    )
    monkeypatch.setattr(
        tokenizer_module,
        "HuggingFaceTokenCounter",
        MagicMock(return_value=token_counter),
    )

    with pytest.raises(
        ModelProvisioningError,
        match="exact token-counting smoke test",
    ):
        cli._verify_runtime_loadability(
            runtime_settings,
            provisioned_models,
        )


def test_runtime_loadability_rejects_missing_model(
    runtime_settings,
):
    """Runtime verification requires both provisioned model entries."""
    with pytest.raises(
        ModelProvisioningError,
        match="embedding and tokenizer",
    ):
        cli._verify_runtime_loadability(
            runtime_settings,
            (),
        )


def test_runtime_loadability_rejects_invalid_revision(
    runtime_settings,
):
    """Runtime verification rejects non-immutable revisions."""
    embedding = ProvisionedModel(
        name="embedding",
        repository_id="BAAI/bge-small-en-v1.5",
        revision="main",
        snapshot_path=None,
    )
    tokenizer = ProvisionedModel(
        name="tokenizer",
        repository_id="Qwen/Qwen2.5-0.5B",
        revision=OTHER_SHA,
        snapshot_path=None,
    )

    with pytest.raises(
        ModelProvisioningError,
        match="immutable model revisions",
    ):
        cli._verify_runtime_loadability(
            runtime_settings,
            (embedding, tokenizer),
        )


def test_main_provisions_models_in_development(
    tmp_path,
    monkeypatch,
    specifications,
    provisioned_models,
    capsys,
):
    """Development mode provisions and records resolved revisions."""
    settings = SimpleNamespace(
        app_env="development",
        embedding_model=specifications[0].repository_id,
        embedding_revision=None,
        tokenizer_model=specifications[1].repository_id,
        tokenizer_revision=None,
    )

    provisioner = MagicMock()
    provisioner.provision.side_effect = provisioned_models
    runtime_verifier = MagicMock()

    monkeypatch.setattr(cli.Settings, "from_env", lambda: settings)
    monkeypatch.setattr(
        cli,
        "ModelProvisioner",
        lambda **kwargs: provisioner,
    )
    monkeypatch.setattr(
        cli,
        "_verify_runtime_loadability",
        runtime_verifier,
    )
    monkeypatch.setattr(cli, "_HF_HOME", tmp_path)
    monkeypatch.setattr(cli, "_HUB_CACHE_DIR", tmp_path / "hub")

    result = cli.main([])

    assert result == 0
    assert provisioner.provision.call_count == 2
    runtime_verifier.assert_called_once_with(
        settings,
        provisioned_models,
    )
    assert (tmp_path / cli._MANIFEST_FILENAME).is_file()

    output = capsys.readouterr().out
    assert (
        "Model provisioning and runtime offline verification completed successfully."
        in output
    )
    assert VALID_SHA in output
    assert OTHER_SHA in output


def test_main_rejects_unpinned_production_models(monkeypatch, capsys):
    """Production rejects model revisions that are not pinned."""
    settings = SimpleNamespace(
        app_env="production",
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_revision=None,
        tokenizer_model="Qwen/Qwen2.5-0.5B",
        tokenizer_revision=VALID_SHA,
    )

    monkeypatch.setattr(cli.Settings, "from_env", lambda: settings)

    result = cli.main([])

    assert result == 1
    assert "Production requires an immutable" in capsys.readouterr().err


def test_main_check_mode_fails_without_manifest(
    tmp_path,
    monkeypatch,
    capsys,
):
    """Check mode fails when provisioning has not been run."""
    settings = SimpleNamespace(
        app_env="development",
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_revision=None,
        tokenizer_model="Qwen/Qwen2.5-0.5B",
        tokenizer_revision=None,
    )

    monkeypatch.setattr(cli.Settings, "from_env", lambda: settings)
    monkeypatch.setattr(cli, "_HF_HOME", tmp_path)
    monkeypatch.setattr(cli, "_HUB_CACHE_DIR", tmp_path / "hub")

    result = cli.main(["--check"])

    assert result == 1
    assert "Model manifest does not exist" in capsys.readouterr().err


def test_main_check_mode_verifies_snapshots_and_runtime(
    tmp_path,
    monkeypatch,
    provisioned_models,
    capsys,
):
    """Check mode verifies snapshots and runtime without provisioning."""
    settings = SimpleNamespace(
        app_env="development",
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_revision=None,
        tokenizer_model="Qwen/Qwen2.5-0.5B",
        tokenizer_revision=None,
        embedding_device=None,
    )

    manifest_path = tmp_path / cli._MANIFEST_FILENAME
    cli._write_manifest(manifest_path, provisioned_models)

    provisioner = MagicMock()
    provisioner.check.side_effect = provisioned_models

    runtime_verifier = MagicMock()

    monkeypatch.setattr(cli.Settings, "from_env", lambda: settings)
    monkeypatch.setattr(
        cli,
        "ModelProvisioner",
        lambda **kwargs: provisioner,
    )
    monkeypatch.setattr(cli, "_HF_HOME", tmp_path)
    monkeypatch.setattr(cli, "_HUB_CACHE_DIR", tmp_path / "hub")
    monkeypatch.setattr(
        cli,
        "_verify_runtime_loadability",
        runtime_verifier,
    )

    result = cli.main(["--check"])

    assert result == 0
    assert provisioner.check.call_count == 2
    assert provisioner.provision.call_count == 0
    runtime_verifier.assert_called_once_with(
        settings,
        provisioned_models,
    )

    assert (
        "All model snapshots and runtime offline checks passed successfully."
        in capsys.readouterr().out
    )


def test_main_reports_settings_errors(monkeypatch, capsys):
    """Configuration errors are returned as CLI failures."""

    def raise_settings_error():
        raise ValueError("Invalid test configuration.")

    monkeypatch.setattr(
        cli.Settings,
        "from_env",
        raise_settings_error,
    )

    result = cli.main([])

    assert result == 1
    assert "Invalid test configuration." in capsys.readouterr().err
