"""
Hugging Face tokenizer adapter for PlugRAG.

This infrastructure adapter implements the application-level TokenCounter
contract using a Hugging Face AutoTokenizer.

Responsibilities:
    - Load the configured tokenizer once during construction.
    - Respect local-only versus remote tokenizer resolution.
    - Optionally pin tokenizer resolution to a requested revision.
    - Identify the resolved tokenizer revision where metadata permits.
    - Count the exact supplied text without normalization or truncation.
    - Exclude automatically inserted special tokens from context counts.
    - Report an explicit tokenizer identity for evaluation reproducibility.
    - Translate recognized tokenizer operational failures into the
      application-level TokenCountingError.

Architectural boundaries:
    - Depends on the application TokenCounter contract.
    - Does not depend on application services or API components.
    - Does not download tokenizer files unless explicitly permitted.
    - Does not silently fall back to an approximate counting strategy.
"""

from __future__ import annotations

from typing import Any

from plugrag.application.context.token_counter import TokenCount
from plugrag.application.context.token_counting_errors import (
    TokenCountingError,
)


class HuggingFaceTokenCounter:
    """
    Exact token counter backed by a Hugging Face tokenizer.

    The tokenizer is loaded once and reused for subsequent calls.

    Args:
        model_name:
            Hugging Face model identifier or local tokenizer directory.
        local_files_only:
            When True, tokenizer resolution must use locally available
            files. No network download is permitted.
        revision:
            Optional Hugging Face revision used during tokenizer
            resolution. Production deployments should provide an
            immutable commit hash for reproducible token accounting.

    Notes:
        Counts are exact for the tokenizer that was successfully loaded.
        They are not a guarantee of identical token accounting inside
        every generation provider or model-serving configuration.

        Special tokens are excluded because this adapter measures the
        supplied context text itself, not a complete model-specific
        generation input with provider-added framing.

        The counter identity prefers the resolved Hugging Face commit
        hash exposed by the loaded tokenizer. If that metadata is
        unavailable, it uses the explicitly configured revision.
        If neither is available, the identity is marked unversioned.

        A configured branch or tag is not necessarily immutable.
        Deployments requiring strict reproducibility should pin a commit
        hash rather than relying on a mutable revision name.
    """

    def __init__(
        self,
        model_name: str,
        *,
        local_files_only: bool = True,
        revision: str | None = None,
    ) -> None:
        if not isinstance(model_name, str):
            raise TypeError("Tokenizer model name must be a string.")

        normalized_model_name = model_name.strip()

        if not normalized_model_name:
            raise ValueError("Tokenizer model name must not be empty.")

        if not isinstance(local_files_only, bool):
            raise TypeError("local_files_only must be a boolean.")

        if revision is not None:
            if not isinstance(revision, str):
                raise TypeError("revision must be a string or None.")

            if not revision or not revision.strip():
                raise ValueError("revision must not be empty.")

            if revision != revision.strip():
                raise ValueError(
                    "revision must not contain surrounding whitespace."
                )

        self._model_name = normalized_model_name
        self._local_files_only = local_files_only
        self._requested_revision = revision

        try:
            # Import lazily so importing PlugRAG infrastructure does not
            # require the optional Transformers dependency immediately.
            from transformers import AutoTokenizer

        except ImportError as exc:
            raise TokenCountingError(
                "Hugging Face token counting requires the optional "
                "'transformers' dependency. Install the tokenizer "
                "dependencies before starting PlugRAG."
            ) from exc

        # Build loader arguments explicitly. Omitting revision when it is
        # unset preserves compatibility with existing local tokenizer
        # configurations and avoids passing an unnecessary None value.
        loader_kwargs: dict[str, Any] = {
            "local_files_only": self._local_files_only,
        }

        if self._requested_revision is not None:
            loader_kwargs["revision"] = self._requested_revision

        try:
            self._tokenizer: Any = AutoTokenizer.from_pretrained(
                self._model_name,
                **loader_kwargs,
            )

        except (OSError, RuntimeError, ValueError) as exc:
            resolution_mode = (
                "local tokenizer files"
                if self._local_files_only
                else "the configured tokenizer source"
            )

            raise TokenCountingError(
                f"Unable to load tokenizer {self._model_name!r} "
                f"using {resolution_mode}."
            ) from exc

        tokenizer_class = type(self._tokenizer).__name__
        resolved_revision = self._resolve_revision(self._tokenizer)

        # Version 2 makes revision identity an explicit part of the
        # counting strategy. Evaluation records can therefore distinguish
        # different tokenizer revisions even when the model name and
        # tokenizer implementation class remain unchanged.
        self._counter_id = (
            f"huggingface-auto-tokenizer-v2:"
            f"{self._model_name}:"
            f"{tokenizer_class}:"
            f"{resolved_revision}"
        )

    def _resolve_revision(self, tokenizer: Any) -> str:
        """
        Resolve the best available tokenizer revision identifier.

        Hugging Face tokenizers commonly expose the resolved commit hash
        through init_kwargs["_commit_hash"]. Some implementations may
        expose it directly as an attribute.

        The loaded tokenizer's resolved commit takes precedence over the
        requested revision because a mutable branch or tag may resolve
        to a different commit.

        Returns:
            The resolved commit hash, configured revision, or the
            explicit "unversioned" marker.
        """

        init_kwargs = getattr(tokenizer, "init_kwargs", None)

        if isinstance(init_kwargs, dict):
            commit_hash = init_kwargs.get("_commit_hash")

            if isinstance(commit_hash, str) and commit_hash.strip():
                return commit_hash.strip()

        direct_commit_hash = getattr(tokenizer, "_commit_hash", None)

        if (
            isinstance(direct_commit_hash, str)
            and direct_commit_hash.strip()
        ):
            return direct_commit_hash.strip()

        if self._requested_revision is not None:
            return self._requested_revision

        return "unversioned"

    @property
    def counter_id(self) -> str:
        """Return the stable identity of this counting implementation."""

        return self._counter_id

    def count_tokens(self, text: str) -> TokenCount:
        """
        Count tokens in the exact supplied text.

        The input is not stripped, normalized, truncated, or otherwise
        modified before tokenization.

        Args:
            text:
                Complete text whose tokens must be counted.

        Returns:
            An exact TokenCount associated with this tokenizer.

        Raises:
            TypeError:
                If text is not a string.
            TokenCountingError:
                If the underlying tokenizer cannot complete counting.
        """

        if not isinstance(text, str):
            raise TypeError("Token counting input must be a string.")

        try:
            token_ids = self._tokenizer.encode(
                text,
                add_special_tokens=False,
            )

        except (OSError, RuntimeError, ValueError) as exc:
            raise TokenCountingError(
                f"Tokenizer {self._model_name!r} failed to count tokens."
            ) from exc

        return TokenCount(
            count=len(token_ids),
            counter_id=self._counter_id,
            is_exact=True,
        )


__all__ = ["HuggingFaceTokenCounter"]
