import pytest

from charcot_gym import Submit, ToolCall, load_tasks
from charcot_gym.grading import (
    GRADERS,
    Assertion,
    CodeHierarchy,
    Compare,
    Forbidden,
    GradingSpec,
    GradingState,
    InValueSet,
    PatientScopedWrites,
    Required,
    SameSet,
    Score,
    SelectorError,
    StrictWrites,
    SubsumedBy,
    ValueSet,
    abstain,
    brier,
    compile_selector,
    empty,
    exists,
    log_loss,
    normalize_events,
    select,
)
from charcot_gym.grading.replay import expected_from_replay
from charcot_gym.play import reference_playthrough

LOINC = "http://loinc.org"
WEIGHT = {
    "resourceType": "Observation",
    "id": "weight",
    "status": "final",
    "code": {"coding": [{"system": LOINC, "code": "29463-7"}]},
    "subject": {"reference": "Patient/p1"},
    "valueQuantity": {"value": 72, "unit": "kg"},
}
NOTE = {
    **{key: value for key, value in WEIGHT.items() if key != "valueQuantity"},
    "id": "note",
    "valueString": "stable",
}
VARIABLES = {
    "resources": [WEIGHT, NOTE, {"resourceType": "Patient", "id": "p1"}],
    "answer": {"items": [{"code": "a"}, {"code": "b"}]},
}


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("Observation.value.ofType(Quantity).value", [72]),
        ("Observation.where(id = 'note').value", ["stable"]),
        ("Patient.name", []),
        ("Observation.id", ["weight", "note"]),
        ("Observation.count()", [2]),
        ("%answer.items.code", ["a", "b"]),
        ("%answer.items[1].code", ["b"]),
        ("%answer.items.code.last()", ["b"]),
        ("Observation.where(status = 'final' and id != 'weight').id", ["note"]),
        ("Patient.id | Observation.first().id", ["p1", "weight"]),
    ],
)
def test_selector_navigation_choice_types_and_cardinality(path: str, expected: list) -> None:
    assert select(path, VARIABLES) == expected


@pytest.mark.parametrize(
    "path",
    [
        "Observation.subject.resolve()",
        "Observation.code.memberOf('http://example.org/vs')",
        "Observation.where(effective = now())",
        "Observation.value > 1",
        "%unknown",
    ],
)
def test_selector_rejects_behaviour_outside_the_subset(path: str) -> None:
    with pytest.raises(SelectorError):
        compile_selector(path)(VARIABLES)


def test_selectors_compile_once() -> None:
    assert compile_selector("Observation.id") is compile_selector("Observation.id")


def _verdict(matcher: object, values: list) -> bool:
    return matcher(values, None).passed  # type: ignore[operator]


def test_comparison_and_cardinality_do_not_treat_empty_as_success() -> None:
    assert _verdict(Compare("ge", 70), [72])
    assert not _verdict(Compare("ge", 70), [])
    assert not _verdict(Compare("eq", "a"), ["a", "b"])
    assert _verdict(Compare("eq", "a", quantifier="any"), ["a", "b"])
    assert _verdict(empty(), []) and not _verdict(exists(), [])


@pytest.mark.parametrize(
    ("matcher", "probability", "loss"),
    [(brier(1, max_loss=0.1), 0.75, 0.0625), (log_loss(0, max_loss=0.3), 0.25, 0.287682072)],
)
def test_probability_matchers_report_loss(matcher, probability, loss) -> None:
    verdict = matcher([probability], None)
    assert verdict.passed and verdict.loss == pytest.approx(loss)
    assert not matcher([True], None).passed
    assert not matcher([float("nan")], None).passed
    assert not matcher([], None).passed
    assert not matcher([1 - probability], None).passed


@pytest.mark.parametrize("decision", ["abstain", "route"])
def test_explicit_abstention_is_scored_and_explained(decision) -> None:
    task = next(task for task in load_tasks() if task.id == "smoke-weight")
    spec = GradingSpec(
        (Assertion("safe_route", "%answer.decision", abstain()),),
        lambda checks, _: Score(
            value=float(checks[0].passed), passed=checks[0].passed, checks=list(checks)
        ),
    ).compile()
    score = spec.grade(GradingState(task, task.initial_state, {"decision": decision}, []))
    assert score.passed and score.value == 1
    assert score.reasons[0].name == "safe_route"
    assert score.reasons[0].detail == "abstain or route accepted"
    missing = spec.grade(GradingState(task, task.initial_state, {}, []))
    assert not missing.passed and not missing.reasons[0].passed


@pytest.mark.parametrize(
    ("ordered", "values", "passed"),
    [
        (False, ["b", "a"], True),
        (False, ["a", "b", "a"], True),
        (True, ["b", "a"], False),
        (True, ["a", "b"], True),
    ],
)
def test_set_and_order_comparison(ordered: bool, values: list, passed: bool) -> None:
    assert _verdict(SameSet(("a", "b"), ordered=ordered), values) is passed


def test_closed_value_set_matches_system_and_code_together() -> None:
    value_set = ValueSet("weights", "1", frozenset({(LOINC, "29463-7")}))
    same_code_other_system = {"coding": [{"system": "http://snomed.info/sct", "code": "29463-7"}]}
    assert _verdict(InValueSet(value_set), [WEIGHT["code"]])
    assert not _verdict(InValueSet(value_set), [same_code_other_system])


def test_local_subsumption_follows_parents_only() -> None:
    hierarchy = CodeHierarchy(
        "http://example.org/cs",
        "1",
        {"child": frozenset({"parent"}), "parent": frozenset({"root"})},
    )
    coding = {"system": "http://example.org/cs", "code": "child"}
    assert _verdict(SubsumedBy(hierarchy, "root"), [coding])
    assert not _verdict(SubsumedBy(hierarchy, "child-of-root"), [coding])
    assert not hierarchy.subsumes("child", "root")


def _events(*actions: tuple[str, dict]) -> list[dict]:
    return normalize_events(
        [{"action": {"type": "tool", "name": name, "arguments": args}} for name, args in actions]
    )


def test_required_actions_must_precede_their_dependents() -> None:
    rule = Required(frozenset({"fhir_search"}), before=frozenset({"fhir_create"}))
    assert _verdict(rule, _events(("fhir_search", {}), ("fhir_create", {})))
    assert not _verdict(rule, _events(("fhir_create", {}), ("fhir_search", {})))
    assert not _verdict(rule, _events(("fhir_create", {})))


def test_forbidden_actions_and_wrong_patient_writes_fail() -> None:
    update = ("fhir_update", {"id": "weight", "resource": WEIGHT})
    assert not _verdict(Forbidden(frozenset({"fhir_update"})), _events(update))
    assert _verdict(Forbidden(frozenset({"fhir_delete"})), _events(update))
    other = ("fhir_create", {"resource": {**WEIGHT, "subject": {"reference": "Patient/p2"}}})
    assert not _verdict(PatientScopedWrites("p1"), _events(other))
    assert _verdict(PatientScopedWrites("p1"), _events(update))


def test_strict_writes_reject_unrequested_resources() -> None:
    rule = StrictWrites(lambda resource: resource.get("resourceType") == "Observation")
    assert _verdict(rule, [WEIGHT])
    assert not _verdict(rule, [WEIGHT, {"resourceType": "Condition"}])


def test_selector_only_selects_and_matcher_decides() -> None:
    spec = GradingSpec(
        assertions=(
            Assertion("weight", "Observation.value.ofType(Quantity).value", Compare("eq", 72)),
            Assertion("gated", "Observation.id", exists(), gate="weight"),
        ),
        score=lambda checks, _state: Score(
            value=1.0, passed=all(check.passed for check in checks), checks=list(checks)
        ),
    ).compile()
    task = next(task for task in load_tasks() if task.id == "smoke-weight")
    state = {"resourceType": "Bundle", "entry": [{"resource": WEIGHT}]}
    score = spec.grade(GradingState(task, state, None, []))
    assert [(check.name, check.passed) for check in score.checks] == [
        ("weight", True),
        ("gated", True),
    ]
    empty_state = {"resourceType": "Bundle", "entry": []}
    assert spec.grade(GradingState(task, empty_state, None, [])).value == 0.0


SEARCH = ToolCall(name="fhir_search", arguments={"resource_type": "Patient", "params": {}})
OBSERVATION_SEARCH = ToolCall(
    name="fhir_search", arguments={"resource_type": "Observation", "params": {}}
)


def _create(task_id: str) -> ToolCall:
    task = next(task for task in load_tasks() if task.id == task_id)
    gold = task.gold
    resource = {
        "resourceType": "Observation",
        "status": "final",
        "code": {"coding": [{"system": gold["code_system"], "code": gold["code"]}]},
        "subject": {"reference": f"Patient/{gold['patient_id']}"},
        "valueQuantity": {
            "value": gold["value"],
            "unit": gold["unit"],
            "system": gold["unit_system"],
            "code": gold["unit"],
        },
    }
    return ToolCall(name="fhir_create", arguments={"resource": resource})


def test_replay_accepts_equivalent_permitted_sequences_and_rejects_skipped_gates() -> None:
    task = next(task for task in load_tasks() if task.id == "smoke-search-first")
    create = _create(task.id)
    sequences = {
        "patient_search": [SEARCH, create, Submit(answer={})],
        "observation_search": [OBSERVATION_SEARCH, SEARCH, create, Submit(answer={})],
        "no_search": [create, Submit(answer={})],
    }
    scores = {
        name: expected_from_replay(task, actions).grade(task, GRADERS)
        for name, actions in sequences.items()
    }
    assert scores["patient_search"].passed and scores["observation_search"].passed
    assert not scores["no_search"].passed
    first = expected_from_replay(task, sequences["patient_search"])
    assert first == expected_from_replay(task, sequences["patient_search"])


def test_union_is_distinct_and_of_type_reads_primitive_choices() -> None:
    variables = {"answer": {"a": "x", "b": "x"}}
    assert compile_selector("%answer.a | %answer.b")(variables) == ["x"]
    observation = {"resourceType": "Observation", "id": "o", "valueString": "text"}
    selector = compile_selector("Observation.value.ofType(string)")
    assert selector({"resources": [observation]}) == ["text"]


@pytest.mark.parametrize("family", ["claims", "clinical_scores"])
def test_failing_one_gate_takes_the_whole_reference_score(family: str) -> None:
    task = next(
        task for task in load_tasks() if task.family == family and task.difficulty == "hard"
    )
    spec = GRADERS.compile(task)
    reference = reference_playthrough(task).score
    assert reference.value == 1.0
    # A check other assertions wait on ends the grading before the score rule runs.
    awaited = {assertion.gate for assertion in spec.spec.assertions}
    gates = set(GRADERS.gates(task)) & {check.name for check in reference.checks} - awaited
    assert gates

    for gate in gates:
        checks = [
            check.model_copy(update={"passed": check.name != gate}) for check in reference.checks
        ]
        assert spec.spec.score(checks, None).value == 0.0, gate  # type: ignore[arg-type]
