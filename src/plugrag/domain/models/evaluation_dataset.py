
"""
Evaluation dataset domain model.

An EvaluationDataset groups independently authored EvaluationCase
instances into a named, reproducible retrieval benchmark.

The dataset is immutable after construction. This prevents evaluation
results from silently changing because a caller mutates the original
list of cases.
"""

from dataclasses import dataclass

from plugrag.domain.models.evaluation_case import EvaluationCase


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    """
    A named collection of retrieval evaluation cases.

    Attributes:
        name:
            Human-readable dataset name.
        cases:
            Evaluation cases belonging to this dataset.
        description:
            Optional explanation of the dataset's purpose or scope.

    Case IDs must be unique within a dataset so that individual results
    can be traced back to their source evaluation case.
    """

    name: str
    cases: tuple[EvaluationCase, ...]
    description: str = ""

    def __post_init__(self) -> None:
        """Validate and normalize the evaluation dataset."""

        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Evaluation dataset name cannot be empty.")

        if not isinstance(self.cases, (list, tuple)):
            raise TypeError(
                "Evaluation cases must be supplied as a list or tuple."
            )

        if not self.cases:
            raise ValueError("Evaluation dataset must contain at least one case.")

        if not isinstance(self.description, str):
            raise TypeError("Evaluation dataset description must be a string.")

        normalized_cases: list[EvaluationCase] = []
        seen_case_ids: set[str] = set()

        for index, case in enumerate(self.cases):
            if not isinstance(case, EvaluationCase):
                raise TypeError(
                    f"Item at index {index} must be an EvaluationCase instance."
                )

            if case.case_id in seen_case_ids:
                raise ValueError(
                    f"Duplicate evaluation case ID: {case.case_id!r}."
                )

            seen_case_ids.add(case.case_id)
            normalized_cases.append(case)

        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "cases", tuple(normalized_cases))
        object.__setattr__(self, "description", self.description.strip())

    @property
    def case_count(self) -> int:
        """Return the number of evaluation cases in the dataset."""
        return len(self.cases)
