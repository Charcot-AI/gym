"""Grade smoke-test tasks: one synthetic body-weight observation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from charcot_gym.grading.matchers import InValueSet, Predicate, ValueSet, Verdict
from charcot_gym.grading.results import Check, Score
from charcot_gym.grading.rules import Required
from charcot_gym.grading.spec import Assertion, GateEffect, GradingSpec
from charcot_gym.grading.state import GradingState
from charcot_gym.task import Task

_OBSERVATIONS = "Observation"


def smoke_spec(*, require_search: bool = False, precision_gate: bool = False) -> Any:
    def build(task: Task) -> GradingSpec:
        gold = task.gold
        system, value = gold.get("code_system"), gold.get("code")
        codes = frozenset({(str(system), str(value))}) if system and value else frozenset()
        code = InValueSet(ValueSet("smoke-code", "1", codes))

        def matches(resource: Mapping[str, Any]) -> bool:
            quantity = resource.get("valueQuantity")
            subject = resource.get("subject")
            return (
                resource.get("resourceType") == gold.get("resource_type")
                and resource.get("status") == "final"
                and code([resource.get("code")], None).passed  # type: ignore[arg-type]
                and isinstance(quantity, dict)
                and quantity.get("value") == gold.get("value")
                and quantity.get("unit") == gold.get("unit")
                and quantity.get("code") == gold.get("unit")
                and quantity.get("system") == gold.get("unit_system")
                and isinstance(subject, dict)
                and subject.get("reference") == f"Patient/{gold.get('patient_id')}"
            )

        def found(values: Sequence[Any], state: GradingState) -> Verdict:
            hits = state.memo("smoke", lambda: sum(matches(item) for item in values))
            return Verdict(
                bool(hits),
                "Expected observation is present." if hits else "Expected observation is missing.",
            )

        def precise(values: Sequence[Any], state: GradingState) -> Verdict:
            extras = len(values) - state.memo("smoke", lambda: sum(matches(i) for i in values))
            return Verdict(
                state.memo("smoke", int) > 0 and extras == 0,
                f"{extras} unrelated observation(s) found.",
            )

        assertions = [Assertion("expected_observation", _OBSERVATIONS, Predicate(found))]
        if precision_gate:
            assertions.append(Assertion("observation_precision", _OBSERVATIONS, Predicate(precise)))
        if require_search:
            assertions.append(
                Assertion(
                    "searched_before_submit",
                    "%events",
                    Required(frozenset({"fhir_search"}), before=frozenset({"fhir_create"})),
                )
            )

        def score(checks: Sequence[Check], state: GradingState) -> Score:
            hits = state.memo("smoke", int)
            value = 1.0 if hits else 0.0
            if precision_gate:
                extras = (
                    sum(
                        resource.get("resourceType") == "Observation"
                        for resource in state.resources
                    )
                    - hits
                )
                precision = 1.0 / (extras + 1) if hits and extras <= 1 else 0.0
                value = min(value, precision)
            if require_search and not checks[-1].passed:
                value = 0.0
            return Score(
                value=value,
                passed=value == 1.0 and all(check.passed for check in checks),
                checks=list(checks),
            )

        gates: dict[str, GateEffect] = {"searched_before_submit": "zero"} if require_search else {}
        return GradingSpec(tuple(assertions), score, gates=gates)

    return build
