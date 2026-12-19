"""Shared answer and decision contracts for synthetic uncertainty episodes."""

from __future__ import annotations

import hashlib
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

FAMILY = "clinical_uncertainty"
REPEAT_TOOL = "repeat_lab"
ALPHA = 0.1
Decision = Literal["act", "abstain"]
LabValue = Annotated[float, Field(strict=True, ge=0, le=1000)]
Probability = Annotated[float, Field(strict=True, ge=0, le=1)]


def seeded_draw(seed: int, label: str) -> float:
    """Draw uniformly without coupling independent simulation steps."""
    digest = hashlib.sha256(f"{seed}:{label}".encode()).digest()
    return (int.from_bytes(digest[:8], "big") >> 11) / 2**53


class LabInterval(BaseModel):
    """The submitted 5th and 95th percentiles of a lab forecast."""

    model_config = ConfigDict(extra="forbid")

    lower: LabValue
    upper: LabValue

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.lower > self.upper:
            raise ValueError("lower must not exceed upper")
        return self


class LabDecision(BaseModel):
    """A forecast and terminal decision, updated if a repeat was ordered."""

    model_config = ConfigDict(extra="forbid")

    interval: LabInterval
    decision: Decision
    pretest_probability: Probability | None = None
    posttest_probability: Probability | None = None


class LabOrder(BaseModel):
    """Freeze the pre-test forecast when ordering a repeat lab."""

    model_config = ConfigDict(extra="forbid")

    interval: LabInterval
    pretest_probability: Probability | None = None


class OutcomeForecast(BaseModel):
    """A probability for the requested outcome."""

    model_config = ConfigDict(extra="forbid")

    probability: Probability


def terminal_losses(probability: float, false_action_cost: float) -> dict[Decision, float]:
    """Evaluate actions under the simulator's asymmetric loss."""
    return {"act": false_action_cost * (1 - probability), "abstain": probability}


def best_decision(losses: dict[Decision, float]) -> Decision:
    """Choose the lowest-loss terminal action."""
    return min(losses, key=losses.__getitem__)
