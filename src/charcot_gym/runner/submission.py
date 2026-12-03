"""Shared submission metadata validation."""

import json
from pathlib import Path
from typing import Any

TRAINING_DECLARATIONS = ("yes", "no")


def validate_training_declaration(value: object) -> None:
    """Require an explicit yes or no when a declaration is present."""
    if value not in TRAINING_DECLARATIONS:
        raise ValueError("trained_on_public_split must be yes or no")


def read_submission_metadata(path: Path) -> dict[str, Any]:
    """Load submission metadata and validate the optional training declaration."""
    submission = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(submission, dict):
        raise ValueError(f"submission.json must contain an object: {path}")
    if "trained_on_public_split" in submission:
        try:
            validate_training_declaration(submission["trained_on_public_split"])
        except ValueError as error:
            raise ValueError(f"{error}: {path}") from error
    return submission
