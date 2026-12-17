"""Assertions, grading specs and their once-compiled form."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from charcot_gym.grading.matchers import Matcher, Verdict
from charcot_gym.grading.results import Check, Score
from charcot_gym.grading.selectors import Selector, compile_selector
from charcot_gym.grading.state import GradingState

ScoreRule = Callable[[Sequence[Check], GradingState], Score]


@dataclass(frozen=True)
class Assertion:
    """Select values from state with `path` and decide them with `matcher`.

    A `halt` assertion ends grading with a zero score when it fails. An assertion with a
    `gate` runs only when the named earlier check passed; otherwise grading ends with a zero
    score. A `failures_only` assertion adds its check only when it fails.
    """

    name: str
    path: str
    matcher: Matcher
    halt: bool = False
    gate: str | None = None
    failures_only: bool = False


# What failing a gate alone does to the score: zero it, multiply it, cap it, or only fail it.
GateEffect = Literal["zero", "factor", "cap", "fail"]


@dataclass(frozen=True)
class GradingSpec:
    """Assertions in check order, selector variables and the rule that scores the checks.

    `gates` maps each check whose failure alone weighs on the whole score to what it does to it.
    """

    assertions: tuple[Assertion, ...]
    score: ScoreRule
    variables: Mapping[str, Any] = field(default_factory=dict)
    gates: Mapping[str, GateEffect] = field(default_factory=dict)

    @property
    def requires_audit(self) -> bool:
        """Whether a matcher opts in to receipt capture before the episode starts."""
        return any(
            getattr(assertion.matcher, "requires_audit", False) for assertion in self.assertions
        )

    def compile(self) -> CompiledSpec:
        return CompiledSpec(self)


def zero_score(checks: Sequence[Check], state: GradingState) -> Score:
    return Score(value=0.0, passed=False, checks=list(checks))


class CompiledSpec:
    """A spec whose selectors are parsed once and reused for every episode."""

    __slots__ = ("_steps", "spec")

    def __init__(self, spec: GradingSpec) -> None:
        self.spec = spec
        self._steps: tuple[tuple[Assertion, Selector], ...] = tuple(
            (assertion, compile_selector(assertion.path)) for assertion in spec.assertions
        )

    @property
    def gates(self) -> dict[str, GateEffect]:
        """The checks that gate the whole score and their effect on it, in check order."""
        steps = [assertion for assertion, _ in self._steps]
        # A check that halts the grading, or that later assertions wait on, ends it at zero.
        ending = {step.gate for step in steps} | {step.name for step in steps if step.halt}
        gates: dict[str, GateEffect] = {}
        for step in steps:
            if step.name in ending:
                gates[step.name] = "zero"
            elif step.name in self.spec.gates:
                gates[step.name] = self.spec.gates[step.name]
        return gates

    def grade(self, state: GradingState) -> Score:
        variables = state.variables(self.spec.variables)
        checks: list[Check] = []
        reasons: list[Check] = []
        passed: dict[str, bool] = {}
        for assertion, selector in self._steps:
            if assertion.gate is not None and not passed[assertion.gate]:
                reasons.append(
                    Check(name=assertion.name, passed=False, detail=f"blocked by {assertion.gate}")
                )
                return zero_score(checks, state).model_copy(update={"reasons": reasons})
            verdict: Verdict = assertion.matcher(selector(variables), state)
            passed[assertion.name] = bool(verdict.passed)
            reason = Check(
                name=assertion.name,
                passed=bool(verdict.passed),
                detail=verdict.detail
                or ("assertion passed" if verdict.passed else "assertion failed"),
                loss=verdict.loss,
            )
            reasons.append(reason)
            if not (assertion.failures_only and verdict.passed):
                checks.append(
                    Check(
                        name=assertion.name,
                        passed=reason.passed,
                        detail=verdict.detail,
                        loss=verdict.loss,
                    )
                )
            if assertion.halt and not verdict.passed:
                return zero_score(checks, state).model_copy(update={"reasons": reasons})
        return self.spec.score(checks, state).model_copy(update={"reasons": reasons})
