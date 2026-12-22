"""Unit tests for the Hugging Face token-counter infrastructure adapter."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from plugrag.application.context.token_counting_errors import (
    TokenCountingError,
)
from plugrag.infrastructure.tokenizers.huggingface_token_counter import (
    HuggingFaceTokenCounter,
)


class FakeTokenizer:
    """Small deterministic tokenizer substitute for isolated unit tests."""

    def __init__(
        self,
        *,
        init_kwargs: dict[str, Any] | None = None,
        commit_hash: str | None = None,
    ) -> None:
        self.received_text: str | None = None
        self.add_special_tokens: bool | None = None
        self.encode_error: Exception | None = None
        self.init_kwargs = init_kwargs or {}
        self._commit_hash = commit_hash

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool,
    ) -> list[int]:
        self.received_text = text
        self.add_special_tokens = add_special_tokens

        if self.encode_error is not None:
            raise self.encode_error

        # A deterministic stand-in: one token per whitespace-separated
        # segment. These tests verify adapter behavior, not real tokenization.
        if not text:
            return []

        return list(range(len(text.split())))


class FakeAutoTokenizer:
    """Fake Hugging Face loader with observable constructor arguments."""

    def __init__(
        self,
        tokenizer: FakeTokenizer,
        calls: list[dict[str, Any]],
    ) -> None:
        self.tokenizer = tokenizer
        self.calls = calls

    def from_pretrained(
        self,
        model_name: str,
        **kwargs: Any,
    ) -> FakeTokenizer:
        self.calls.append(
            {
                "model_name": model_name,
                **kwargs,
            }
        )
        return self.tokenizer


@pytest.fixture
def fake_tokenizer() -> FakeTokenizer:
    return FakeTokenizer()


@pytest.fixture
def patch_tokenizer_loader(
    monkeypatch: pytest.MonkeyPatch,
    fake_tokenizer: FakeTokenizer,
) -> list[dict[str, Any]]:
    """Replace the optional Transformers module with a deterministic fake."""

    calls: list[dict[str, Any]] = []
    fake_loader = FakeAutoTokenizer(fake_tokenizer, calls)

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoTokenizer = fake_loader  # type: ignore[attr-defined]

    # The production adapter imports transformers lazily during
    # construction. Injecting the module here keeps these unit tests
    # independent of whether the real optional dependency is installed.
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        fake_transformers,
    )

    return calls


def test_constructor_loads_tokenizer_with_local_only_policy(
    patch_tokenizer_loader: list[dict[str, Any]],
) -> None:
    counter = HuggingFaceTokenCounter(
        "Qwen/Qwen2.5-0.5B",
        local_files_only=True,
    )

    assert len(patch_tokenizer_loader) == 1
    assert patch_tokenizer_loader[0] == {
        "model_name": "Qwen/Qwen2.5-0.5B",
        "local_files_only": True,
    }
    assert counter.counter_id.startswith(
        "huggingface-auto-tokenizer-v2:"
    )
    assert counter.counter_id.endswith(":unversioned")


def test_constructor_supports_explicit_remote_resolution(
    patch_tokenizer_loader: list[dict[str, Any]],
) -> None:
    HuggingFaceTokenCounter(
        "Qwen/Qwen2.5-0.5B",
        local_files_only=False,
    )

    assert patch_tokenizer_loader[0]["local_files_only"] is False


def test_constructor_passes_explicit_revision_to_loader(
    patch_tokenizer_loader: list[dict[str, Any]],
) -> None:
    revision = "0123456789abcdef0123456789abcdef01234567"

    HuggingFaceTokenCounter(
        "Qwen/Qwen2.5-0.5B",
        revision=revision,
    )

    assert patch_tokenizer_loader[0] == {
        "model_name": "Qwen/Qwen2.5-0.5B",
        "local_files_only": True,
        "revision": revision,
    }


def test_constructor_omits_revision_when_not_configured(
    patch_tokenizer_loader: list[dict[str, Any]],
) -> None:
    HuggingFaceTokenCounter("test-tokenizer")

    assert "revision" not in patch_tokenizer_loader[0]


@pytest.mark.parametrize(
    "revision",
    ["", " ", "  main", "main  "],
)
def test_constructor_rejects_invalid_revision(
    revision: str,
) -> None:
    with pytest.raises(ValueError, match="revision"):
        HuggingFaceTokenCounter(
            "test-tokenizer",
            revision=revision,
        )


def test_constructor_rejects_non_string_revision() -> None:
    with pytest.raises(
        TypeError,
        match="revision must be a string or None",
    ):
        HuggingFaceTokenCounter(
            "test-tokenizer",
            revision=123,  # type: ignore[arg-type]
        )


def test_counter_identity_uses_resolved_commit_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved_commit = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    requested_revision = "main"

    tokenizer = FakeTokenizer(
        init_kwargs={"_commit_hash": resolved_commit},
    )

    calls: list[dict[str, Any]] = []
    fake_loader = FakeAutoTokenizer(tokenizer, calls)
    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoTokenizer = fake_loader  # type: ignore[attr-defined]

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        fake_transformers,
    )

    counter = HuggingFaceTokenCounter(
        "test-tokenizer",
        revision=requested_revision,
    )

    assert counter.counter_id.endswith(
        f":{resolved_commit}"
    )
    assert not counter.counter_id.endswith(
        f":{requested_revision}"
    )


def test_counter_identity_uses_direct_commit_hash_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved_commit = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"

    tokenizer = FakeTokenizer(commit_hash=resolved_commit)

    calls: list[dict[str, Any]] = []
    fake_loader = FakeAutoTokenizer(tokenizer, calls)
    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoTokenizer = fake_loader  # type: ignore[attr-defined]

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        fake_transformers,
    )

    counter = HuggingFaceTokenCounter("test-tokenizer")

    assert counter.counter_id.endswith(f":{resolved_commit}")


def test_counter_identity_falls_back_to_configured_revision(
    patch_tokenizer_loader: list[dict[str, Any]],
) -> None:
    revision = "release-2026-12"

    counter = HuggingFaceTokenCounter(
        "test-tokenizer",
        revision=revision,
    )

    assert counter.counter_id.endswith(f":{revision}")


def test_counter_identity_marks_missing_revision_as_unversioned(
    patch_tokenizer_loader: list[dict[str, Any]],
) -> None:
    counter = HuggingFaceTokenCounter("test-tokenizer")

    assert counter.counter_id.endswith(":unversioned")


def test_counter_identity_includes_tokenizer_implementation(
    patch_tokenizer_loader: list[dict[str, Any]],
) -> None:
    counter = HuggingFaceTokenCounter("test-tokenizer")

    assert "FakeTokenizer" in counter.counter_id
    assert "test-tokenizer" in counter.counter_id


def test_constructor_translates_missing_transformers_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An explicit None entry causes Python's import machinery to raise
    # ModuleNotFoundError, which is a subclass of ImportError.
    monkeypatch.setitem(sys.modules, "transformers", None)

    with pytest.raises(
        TokenCountingError,
        match="optional 'transformers' dependency",
    ) as captured:
        HuggingFaceTokenCounter("test-tokenizer")

    assert isinstance(captured.value.__cause__, ImportError)


def test_count_tokens_returns_exact_token_count(
    patch_tokenizer_loader: list[dict[str, Any]],
    fake_tokenizer: FakeTokenizer,
) -> None:
    counter = HuggingFaceTokenCounter("test-tokenizer")

    result = counter.count_tokens("PlugRAG counts complete contexts")

    assert result.count == 4
    assert result.is_exact is True
    assert result.counter_id == counter.counter_id
    assert fake_tokenizer.received_text == (
        "PlugRAG counts complete contexts"
    )


def test_count_tokens_does_not_add_special_tokens(
    patch_tokenizer_loader: list[dict[str, Any]],
    fake_tokenizer: FakeTokenizer,
) -> None:
    counter = HuggingFaceTokenCounter("test-tokenizer")

    counter.count_tokens("A test context")

    assert fake_tokenizer.add_special_tokens is False


def test_count_tokens_does_not_normalize_input(
    patch_tokenizer_loader: list[dict[str, Any]],
    fake_tokenizer: FakeTokenizer,
) -> None:
    counter = HuggingFaceTokenCounter("test-tokenizer")
    original_text = "  Preserve this text exactly.\n\n"

    counter.count_tokens(original_text)

    assert fake_tokenizer.received_text == original_text


def test_count_tokens_returns_zero_for_empty_text(
    patch_tokenizer_loader: list[dict[str, Any]],
) -> None:
    counter = HuggingFaceTokenCounter("test-tokenizer")

    result = counter.count_tokens("")

    assert result.count == 0
    assert result.is_exact is True


def test_tokenizer_is_loaded_only_once(
    patch_tokenizer_loader: list[dict[str, Any]],
) -> None:
    counter = HuggingFaceTokenCounter("test-tokenizer")

    counter.count_tokens("First request")
    counter.count_tokens("Second request")
    counter.count_tokens("Third request")

    assert len(patch_tokenizer_loader) == 1


@pytest.mark.parametrize("invalid_text", [None, 123, b"bytes", []])
def test_count_tokens_rejects_non_string_input(
    patch_tokenizer_loader: list[dict[str, Any]],
    invalid_text: Any,
) -> None:
    counter = HuggingFaceTokenCounter("test-tokenizer")

    with pytest.raises(TypeError, match="must be a string"):
        counter.count_tokens(invalid_text)


@pytest.mark.parametrize("invalid_model_name", ["", "   "])
def test_constructor_rejects_empty_model_name(
    invalid_model_name: str,
) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        HuggingFaceTokenCounter(invalid_model_name)


def test_constructor_rejects_non_string_model_name() -> None:
    with pytest.raises(TypeError, match="must be a string"):
        HuggingFaceTokenCounter(None)  # type: ignore[arg-type]


def test_constructor_rejects_non_boolean_local_files_only() -> None:
    with pytest.raises(TypeError, match="must be a boolean"):
        HuggingFaceTokenCounter(
            "test-tokenizer",
            local_files_only="true",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "error",
    [
        OSError("tokenizer files unavailable"),
        RuntimeError("tokenizer initialization failed"),
        ValueError("invalid tokenizer configuration"),
    ],
)
def test_constructor_translates_tokenizer_loading_failures(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    def failing_loader(
        model_name: str,
        **kwargs: Any,
    ) -> None:
        raise error

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoTokenizer = SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=failing_loader,
    )

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        fake_transformers,
    )

    with pytest.raises(TokenCountingError) as captured:
        HuggingFaceTokenCounter("test-tokenizer")

    assert captured.value.__cause__ is error


@pytest.mark.parametrize(
    "error",
    [
        OSError("tokenizer operation failed"),
        RuntimeError("tokenizer execution failed"),
        ValueError("tokenization failed"),
    ],
)
def test_count_tokens_translates_tokenization_failures(
    monkeypatch: pytest.MonkeyPatch,
    fake_tokenizer: FakeTokenizer,
    error: Exception,
) -> None:
    def fake_loader(
        model_name: str,
        **kwargs: Any,
    ) -> FakeTokenizer:
        return fake_tokenizer

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoTokenizer = SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=fake_loader,
    )

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        fake_transformers,
    )

    fake_tokenizer.encode_error = error

    counter = HuggingFaceTokenCounter("test-tokenizer")

    with pytest.raises(TokenCountingError) as captured:
        counter.count_tokens("Some context")

    assert captured.value.__cause__ is error
