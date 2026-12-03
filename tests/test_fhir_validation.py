from typing import Any

import pytest
from test_ehr_web_browser import _require_browser

from charcot_gym import ClinicalEnv, Submit, Task, load_tasks, oracle_answer, oracle_turns
from charcot_gym.ehr_web.env import EhrWebConfig, EhrWebEnv
from charcot_gym.ehr_web.oracle import run_oracle
from charcot_gym.fhir_store import FHIRStore
from charcot_gym.fhir_validation import validate_resource

TASKS = load_tasks()
WRITE_TOOLS = {"fhir_create", "fhir_update"}


def _diagnostics(resource: dict[str, Any]) -> list[str]:
    return [
        f"{resource.get('id', '(new)')}: {issue['diagnostics']}"
        for issue in validate_resource(resource)
    ]


@pytest.fixture
def write_issues(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    issues: list[str] = []
    create, update = FHIRStore.create, FHIRStore.update

    def checked_create(store: FHIRStore, resource: dict[str, Any]) -> dict[str, Any]:
        issues.extend(_diagnostics(resource))
        return create(store, resource)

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
