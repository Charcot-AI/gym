import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_ehr_web_browser import _require_browser

from charcot_gym import ClinicalEnv, Submit, Task, ToolCall, load_tasks, oracle_answer, oracle_turns
from charcot_gym.ehr_web.app import create_ehr_app
from charcot_gym.ehr_web.env import EhrWebConfig, EhrWebEnv
from charcot_gym.ehr_web.oracle import run_oracle
from charcot_gym.ehr_web.state import EhrState
from charcot_gym.fhir_store import FHIRStore
from charcot_gym.fhir_validation import validate_resource

TASKS = load_tasks()
WRITE_TOOLS = {"fhir_create", "fhir_update"}


def test_invalid_write_can_be_corrected_without_consuming_id() -> None:
    task = next(task for task in TASKS if task.id == "smoke-weight")
    env = ClinicalEnv([task])
    env.reset(task.id, seed=7)
    assert env._store is not None
    before = env._store.snapshot()
    resource = {
        "resourceType": "MedicationStatement",
        "status": "recorded",
        "medication": {"concept": {"text": "Synthetic medication"}},
        "subject": {"reference": f"Patient/{task.gold['patient_id']}"},
    }
    invalid = resource | {"adherence": {"coding": [{"code": "taking"}]}}
    path = "MedicationStatement.adherence.coding"
    issue = {
        "severity": "error",
        "code": "structure",
        "diagnostics": f"{path}: unknown element",
        "expression": [path],
    }
    rejected = env.step(ToolCall(name="fhir_create", arguments={"resource": invalid}))
    assert not rejected.done and rejected.info["invalid_actions"] == 1
    assert issue["diagnostics"] in rejected.observation.result["error"]
    outcome = rejected.observation.result["operationOutcome"]
    assert outcome["resourceType"] == "OperationOutcome" and issue in outcome["issue"]
    assert env._store.snapshot() == before

    valid = resource | {"adherence": {"code": {"coding": [{"code": "taking"}]}}}
    result = env.step(ToolCall(name="fhir_create", arguments={"resource": valid}))
    created = result.observation.result["resource"]
    assert created == valid | {"id": "medicationstatement-7-1"}

    before = env._store.snapshot()
    update = env.step(
        ToolCall(
            name="fhir_update",
            arguments={
                "resource_type": "MedicationStatement",
                "id": created["id"],
                "resource": invalid,
            },
        )
    )
    assert not update.done
    assert issue in update.observation.result["operationOutcome"]["issue"]
    assert env._store.snapshot() == before


@pytest.mark.parametrize(
    ("resource", "path", "code"),
    [
        ({}, "resourceType", "structure"),
        ({"resourceType": "NotAFHIRType"}, "resourceType", "structure"),
        ({"resourceType": "Patient", "active": []}, "Patient.active", "invalid"),
        ({"resourceType": "Patient", "name": {}}, "Patient.name", "structure"),
        (
            {
                "resourceType": "Observation",
                "status": "final",
                "code": {"text": "Measurement"},
                "valueInteger": 1,
                "valueString": "one",
            },
            "Observation",
            "structure",
        ),
    ],
)
def test_create_validation_feedback(resource: dict[str, Any], path: str, code: str) -> None:
    task = next(task for task in TASKS if task.id == "smoke-weight")
    env = ClinicalEnv([task])
    env.reset(task.id)
    rejected = env.step(ToolCall(name="fhir_create", arguments={"resource": resource}))
    assert not rejected.done
    outcome = rejected.observation.result["operationOutcome"]
    assert outcome["resourceType"] == "OperationOutcome"
    (issue,) = outcome["issue"]
    assert issue["severity"] == "error"
    assert issue["code"] == code
    assert issue["expression"] == [path]
    assert issue["diagnostics"].startswith(f"{path}:")


@pytest.mark.parametrize(
    ("field", "value", "diagnostic"),
    [
        (
            "verificationStatus",
            "confirmed",
            "Condition.verificationStatus: expected CodeableConcept object, got string",
        ),
        (
            "category",
            "problem-list-item",
            "Condition.category: expected array of CodeableConcept, got string",
        ),
        (
            "verificationStatus",
            [{"coding": []}],
            "Condition.verificationStatus: expected CodeableConcept object, got array",
        ),
    ],
)
def test_create_type_mismatch_diagnostics_include_expected_and_actual(
    field: str, value: Any, diagnostic: str
) -> None:
    task = next(task for task in TASKS if task.id == "smoke-weight")
    resource = {
        "resourceType": "Condition",
        "clinicalStatus": {"coding": [{"code": "active"}]},
        "subject": {"reference": f"Patient/{task.gold['patient_id']}"},
        "code": {"text": "Synthetic condition"},
        field: value,
    }
    issues = validate_resource(resource)
    (issue,) = [
        item for item in issues if item["expression"] == [diagnostic.split(":", maxsplit=1)[0]]
    ]
    assert issue["diagnostics"] == diagnostic

    env = ClinicalEnv([task])
    env.reset(task.id)
    assert env._store is not None
    before = env._store.snapshot()
    result = env.step(ToolCall(name="fhir_create", arguments={"resource": resource}))

    assert not result.done and result.info["invalid_actions"] == 1
    assert diagnostic in result.observation.result["error"]
    assert diagnostic in [
        outcome_issue["diagnostics"]
        for outcome_issue in result.observation.result["operationOutcome"]["issue"]
    ]
    assert env._store.snapshot() == before


def test_unknown_root_element_keeps_its_path() -> None:
    resource = {
        "resourceType": "Condition",
        "clinicalStatus": {"coding": [], "root": 1},
        "subject": {"reference": "Patient/synthetic"},
        "code": {"text": "Synthetic condition"},
    }

    assert any(
        issue["expression"] == ["Condition.clinicalStatus.root"]
        and issue["diagnostics"] == "Condition.clinicalStatus.root: unknown element"
        for issue in validate_resource(resource)
    )


def test_update_rejects_unknown_resource_type() -> None:
    task = next(task for task in TASKS if task.id == "smoke-weight")
    env = ClinicalEnv([task])
    env.reset(task.id)
    result = env.step(
        ToolCall(
            name="fhir_update",
            arguments={
                "resource_type": "NotAFHIRType",
                "id": "missing",
                "resource": {"resourceType": "NotAFHIRType"},
            },
        )
    )
    assert not result.done
    outcome = result.observation.result["operationOutcome"]
    assert outcome["resourceType"] == "OperationOutcome"
    assert outcome["issue"][0]["expression"] == ["resourceType"]


def test_create_rejects_encoded_reference_but_accepts_literal_text() -> None:
    task = next(task for task in TASKS if task.id == "smoke-weight")
    env = ClinicalEnv([task])
    env.reset(task.id)
    assert env._store is not None
    before = env._store.snapshot()
    subject = {"reference": f"Patient/{task.gold['patient_id']}"}
    encoded = json.dumps(subject)
    resource = {
        "resourceType": "Observation",
        "status": "final",
        "code": {"coding": [{"code": "example"}]},
        "valueString": encoded,
    }
    rejected = env.step(
        ToolCall(name="fhir_create", arguments={"resource": resource | {"subject": encoded}})
    )
    (issue,) = rejected.observation.result["operationOutcome"]["issue"]
    assert issue["code"] == "invalid"
    assert issue["expression"] == ["Observation.subject"]
    assert env._store.snapshot() == before
    accepted = env.step(
        ToolCall(name="fhir_create", arguments={"resource": resource | {"subject": subject}})
    )
    assert accepted.observation.result["resource"]["valueString"] == encoded


def test_create_reports_unknown_contained_resource_type() -> None:
    task = next(task for task in TASKS if task.id == "smoke-weight")
    env = ClinicalEnv([task])
    env.reset(task.id)
    assert env._store is not None
    before = env._store.snapshot()
    resource = {
        "resourceType": "Observation",
        "status": "final",
        "code": {"coding": [{"code": "example"}]},
        "valueInteger": 1,
        "contained": [{"resourceType": "NotAFHIRType", "id": "unknown"}],
    }
    rejected = env.step(ToolCall(name="fhir_create", arguments={"resource": resource}))
    assert not rejected.done
    outcome = rejected.observation.result["operationOutcome"]
    assert outcome["resourceType"] == "OperationOutcome"
    path = "Observation.contained[0].resourceType"
    assert outcome["issue"] == [
        {
            "severity": "error",
            "code": "structure",
            "diagnostics": f"{path}: unknown resource type 'NotAFHIRType'",
            "expression": [path],
        }
    ]
    assert env._store.snapshot() == before


def test_invalid_browser_write_renders_operation_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    task = next(task for task in TASKS if task.modality == "browser")
    state = EhrState(task, task.seed)
    patient_id = state.patients()[0]["id"]
    original_create = state.store.create

    def malformed_create(resource: dict[str, Any]) -> dict[str, Any]:
        return original_create(resource | {"status": []})

    monkeypatch.setattr(state.store, "create", malformed_create)
    before = state.store.snapshot()
    with TestClient(create_ehr_app(state)) as client:
        response = client.post(
            f"/patients/{patient_id}/notes", data={"note-title": "Note", "note-text": "Text"}
        )
    assert response.status_code == 400
    assert response.headers["content-type"] == "application/fhir+json"
    assert response.json()["resourceType"] == "OperationOutcome"
    assert response.json()["issue"][0]["expression"] == ["DocumentReference.status"]
    assert state.store.snapshot() == before


def _diagnostics(resource: dict[str, Any]) -> list[str]:
    return [
        f"{resource.get('id', '(new)')}: {issue['diagnostics']}"
        for issue in validate_resource(resource)
    ]


@pytest.fixture
def write_issues(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    issues: list[str] = []
    create, update = FHIRStore.create, FHIRStore.update

    def checked_create(store: FHIRStore, resource: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        issues.extend(_diagnostics(resource))
        return create(store, resource, **kwargs)

    def checked_update(
        store: FHIRStore, resource_type: str, resource_id: str, resource: dict[str, Any]
    ) -> dict[str, Any]:
        issues.extend(_diagnostics(resource))
        return update(store, resource_type, resource_id, resource)

    monkeypatch.setattr(FHIRStore, "create", checked_create)
    monkeypatch.setattr(FHIRStore, "update", checked_update)
    return issues


def test_bundled_charts_validate_as_r5() -> None:
    issues = [
        (task.id, issue)
        for task in TASKS
        for entry in task.initial_state.get("entry", [])
        for issue in _diagnostics(entry["resource"])
    ]
    assert not issues, issues


def test_tool_oracle_writes_validate_as_r5(write_issues: list[str]) -> None:
    issues = []
    for task in TASKS:
        if task.modality == "browser":
            continue
        env = ClinicalEnv([task])
        env.reset(task.id, seed=task.seed)
        for turn in oracle_turns(task):
            for action in turn:
                if action.name in WRITE_TOOLS:
                    issues.extend(
                        (task.id, issue) for issue in _diagnostics(action.arguments["resource"])
                    )
                env.step(action)
        if task.panel is None:
            env.step(Submit(answer=oracle_answer(task)))
        assert env.score().value == 1.0, (task.id, env.score())
        issues.extend((task.id, issue) for issue in write_issues)
        write_issues.clear()
    assert not issues, issues


@pytest.mark.parametrize(
    "task", [task for task in TASKS if task.modality == "browser"], ids=lambda task: task.id
)
def test_browser_oracle_writes_validate_as_r5(task: Task, write_issues: list[str]) -> None:
    _require_browser()
    env = EhrWebEnv([task], config=EhrWebConfig(observation=()))
    try:
        score = run_oracle(env, task.id, seed=task.seed)
        assert score.value == 1.0, score
    finally:
        env.close()
    assert not write_issues, write_issues
