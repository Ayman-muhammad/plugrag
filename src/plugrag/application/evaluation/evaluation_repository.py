
"""
Evaluation repository contract.

The repository is an application-owned port because it persists
application-level EvaluationRun objects.

Infrastructure adapters implement this Protocol. The application
service therefore remains independent of JSON, SQLite, PostgreSQL,
filesystem layout, and other persistence technologies.
"""

from typing import Protocol

from plugrag.application.evaluation.evaluation_run import EvaluationRun


class EvaluationRepository(Protocol):
    """
    Persistence contract for evaluation benchmark runs.

    Implementations must preserve the complete EvaluationRun, including
    its result, execution timestamp, run ID, and configuration metadata.

    Expected semantics:
        - save: create a new run; never silently overwrite an existing ID.
        - get: return the matching run, or None if it does not exist.
        - list_runs: return all runs in a deterministic order.
        - delete: return True if a run was deleted, otherwise False.

    Concrete adapters are responsible for enforcing these semantics
    under their respective storage and concurrency models.
    """

    def save(self, run: EvaluationRun) -> None:
        """Persist a new evaluation run."""

    def get(self, run_id: str) -> EvaluationRun | None:
        """Retrieve one run by its unique identifier."""

    def list_runs(self) -> tuple[EvaluationRun, ...]:
        """Return all persisted runs in deterministic order."""

    def delete(self, run_id: str) -> bool:
        """Delete a run and indicate whether it existed."""
