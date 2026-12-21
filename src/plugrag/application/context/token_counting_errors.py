
"""
Application-level exceptions for token-counting operations.

These exceptions describe recognized operational failures encountered
while an application-level token counter performs its counting operation.

The application layer depends only on PlugRAG's shared operational
exception contract. It does not depend on a specific tokenizer,
provider, or infrastructure implementation.
"""

from plugrag.domain.exceptions import PlugRAGOperationalError


class TokenCountingError(PlugRAGOperationalError):
    """
    Raised when a token-counting implementation cannot complete its operation.

    Concrete token counters should translate recognized operational
    failures from their underlying tokenizer or estimation mechanism
    into this application-level exception.

    Invalid inputs, invalid measurement results, and programming errors
    must not be wrapped as TokenCountingError.
    """
