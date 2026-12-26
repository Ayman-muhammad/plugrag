"""Model specifications and asset-selection policies for provisioning."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelSpecification:
    """Immutable description of a Hugging Face repository to provision."""

    name: str
    repository_id: str
    revision: str | None
    allow_patterns: tuple[str, ...] | None = None
    ignore_patterns: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        """Validate model specification values."""

        for field_name in ("name", "repository_id"):
            value = getattr(self, field_name)

            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string.")

            if not value or not value.strip():
                raise ValueError(f"{field_name} must not be empty.")

            if value != value.strip():
                raise ValueError(
                    f"{field_name} must not contain surrounding whitespace."
                )

        if self.revision is not None:
            if not isinstance(self.revision, str):
                raise TypeError("revision must be a string or None.")

            if not self.revision or not self.revision.strip():
                raise ValueError("revision must not be empty.")

            if self.revision != self.revision.strip():
                raise ValueError(
                    "revision must not contain surrounding whitespace."
                )

        for field_name in ("allow_patterns", "ignore_patterns"):
            patterns = getattr(self, field_name)

            if patterns is None:
                continue

            if not isinstance(patterns, tuple):
                raise TypeError(f"{field_name} must be a tuple or None.")

            if not patterns:
                raise ValueError(f"{field_name} must not be empty.")

            if any(
                not isinstance(pattern, str)
                or not pattern
                or not pattern.strip()
                for pattern in patterns
            ):
                raise ValueError(
                    f"{field_name} must contain non-empty strings."
                )


def build_model_specifications(
    *,
    embedding_model: str,
    embedding_revision: str | None,
    tokenizer_model: str,
    tokenizer_revision: str | None,
) -> tuple[ModelSpecification, ModelSpecification]:
    """
    Build provisioning specifications from application settings.

    The embedding repository is provisioned completely because
    Sentence Transformers may require multiple repository files.

    The tokenizer repository is restricted to configuration,
    vocabulary, and tokenizer assets. Model weight files are excluded.
    """

    embedding = ModelSpecification(
        name="embedding",
        repository_id=embedding_model,
        revision=embedding_revision,
    )

    tokenizer = ModelSpecification(
        name="tokenizer",
        repository_id=tokenizer_model,
        revision=tokenizer_revision,
        allow_patterns=(
            "*.json",
            "*.txt",
            "*.model",
            "*.tiktoken",
        ),
        ignore_patterns=(
            "*.safetensors",
            "*.bin",
            "*.pt",
            "*.pth",
            "*.onnx",
            "*.gguf",
        ),
    )

    return embedding, tokenizer
