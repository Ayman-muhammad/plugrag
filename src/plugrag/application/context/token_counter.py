
"""
Application-level token-counting contract.

Context assembly must budget the complete rendered context using a
token-counting implementation appropriate to the target model.

This module deliberately does not depend on a particular tokenizer,
LLM provider, or infrastructure library.

A counter may provide:
    - An exact count for a specifically identified tokenizer.
    - An estimate from a documented approximation strategy.

The distinction is carried in every TokenCount result so callers
cannot accidentally interpret an estimate as an exact measurement.

Operational failures during counting are represented by
TokenCountingError, allowing application services to handle recognized
tokenizer failures without depending on infrastructure-specific errors.
"""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class TokenCount:
    """
    Immutable result of counting tokens in a text value.

    Attributes:
        count:
            Number of tokens reported by the counting implementation.
        counter_id:
            Stable identifier for the tokenizer or estimation strategy.
            Exact tokenizer versions and estimator versions should be
            distinguishable through this identifier.
        is_exact:
            True only when the implementation has counted tokens using
            the identified tokenizer, rather than estimating the count.

    The count refers to the exact input string supplied to the counter.
    Implementations must not silently trim, normalize, or otherwise
    transform that string before counting it.
    """

    count: int
    counter_id: str
    is_exact: bool

    def __post_init__(self) -> None:
        """Validate the reported count and its measurement identity."""

        if isinstance(self.count, bool) or not isinstance(self.count, int):
            raise TypeError("Token count must be a non-negative integer.")

        if self.count < 0:
            raise ValueError("Token count cannot be negative.")

        if not isinstance(self.counter_id, str) or not self.counter_id.strip():
            raise ValueError("Counter ID must be a non-empty string.")

        if not isinstance(self.is_exact, bool):
            raise TypeError("Token count exactness must be a boolean.")

        # Normalize surrounding whitespace while preserving the identifier.
        object.__setattr__(self, "counter_id", self.counter_id.strip())


class TokenCounter(Protocol):
    """
    Contract for application-compatible token-counting implementations.

    Implementations may use an exact tokenizer or a documented estimation
    strategy. The implementation must identify itself in every returned
    TokenCount.

    Contract:
        - Accept the exact text to be measured.
        - Return a non-negative token count.
        - Return zero for empty input when the underlying strategy defines
          empty text as containing zero tokens.
        - Identify the tokenizer or estimation strategy consistently.
        - Set is_exact to False whenever the result is an estimate.
        - Do not silently modify the input text before counting it.
        - Translate recognized operational failures into TokenCountingError.
        - Preserve invalid-input and programming errors without disguising
          them as operational failures.

    Tokenizer loading, model compatibility, caching, and optional
    dependencies belong to the concrete implementation, not this
    application-level contract.
    """

    def count_tokens(self, text: str) -> TokenCount:
        """
        Count or estimate the tokens in the supplied text.

        Args:
            text:
                Exact text whose token count is required.

        Returns:
            TokenCount containing the measurement and its identity.

        Raises:
            TypeError:
                If the supplied text is not a string.
            ValueError:
                If the supplied text violates implementation constraints.
            TokenCountingError:
                If a recognized operational failure prevents counting.
        """
        ...
