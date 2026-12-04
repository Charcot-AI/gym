from __future__ import annotations

import base64
import json
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from test_runner import FakeModel, assistant_message, model_config

from charcot_gym import ClinicalEnv, Submit, Task, ToolCall, replay
from charcot_gym.clinical_case import acquisition_phase
from charcot_gym.images import read_task_image
from charcot_gym.runner.episode import run_episode
from charcot_gym.task import ClinicalCase

IMAGE = "tasks/claims/images/01275a0bac4952dfcbe9.png"
PHASES = ("triage", "stabilization", "management")
ASSESS = ToolCall(
    name="record_assessment",
    arguments={
        "summary": "The patient reports weakness.",
        "differential": [{"code": "R53.1", "status": "differential"}],
        "next_step": "Reassess the patient.",
    },
)
STABILIZE = ToolCall(
    name="intervene",
    arguments={"kind": "stabilize", "code": "G0380", "reason": "Hemodynamic instability"},
)
EXAMINE = ToolCall(name="examine", arguments={"systems": ["cardiovascular"]})
ORDER = ToolCall(name="order_test", arguments={"code": "G0403", "reason": "Check rhythm"})
REVIEW = ToolCall(name="review_prior", arguments={"resource_id": "prior-tracing"})


def _wait(minutes: int) -> ToolCall:
    return ToolCall(name="wait", arguments={"minutes": minutes})


def _case(**overrides: Any) -> dict[str, Any]:
    return {
        "start": "2027-01-01T00:00:00Z",
        "phases": PHASES,
        "presentation": {
            "chief_complaint": "Weakness",
            "context": "Seen in the emergency department",
        },
        "facts": [
            {
                "id": "worse",
                "source": "event",
                "topics": ["decline"],
                "phase": "stabilization",
                "value": "The patient becomes unresponsive.",
            }
        ],
        "events": [
            {"id": "decline", "at_minutes": 9, "fact": "worse", "unless_actions": ["stabilize"]}
        ],
        "actions": [
            {"id": "stabilize", "tool": "intervene", "code": "G0380", "kind": "stabilize"},
            {"id": "ecg", "tool": "order_test", "code": "G0403", "result_minutes": 2},
        ],
        "unstable": True,
        "gold": {"diagnosis": {"system": "http://hl7.org/fhir/sid/icd-10-cm", "code": "R53.1"}},
        **overrides,
    }


def _task(case: dict[str, Any], *, modality: str = "text", split: str = "public") -> Task:
    return Task.model_validate(
        {
            "id": "acute-case-test",
            "family": "acute_care",
            "split": split,
            "version": "1",
            "prompt": "Evaluate this patient.",
            "modality": modality,
            "tools": (ASSESS.name, STABILIZE.name, EXAMINE.name, ORDER.name, REVIEW.name, "wait"),
            "initial_state": {
                "resourceType": "Bundle",
                "type": "collection",
                "entry": [{"resource": {"resourceType": "Patient", "id": "patient"}}],
            },
            "max_steps": 12,
            "gold": {},
            "verifier": "smoke_weight",
            "case": case,
        }
    )


def _start(task: Task) -> ClinicalEnv:
    env = ClinicalEnv([task])
    assert env.reset(task.id, seed=4).result["phase"] == "triage"
    assert env.step(ASSESS).observation.result["phase"] == "stabilization"
    return env


@pytest.mark.parametrize("prevent", [True, False])
def test_event_resolves_once_with_or_without_prevention(prevent: bool) -> None:
    task = _task(_case())
    env = _start(task)
    if prevent:
        env.step(STABILIZE)
    result = env.step(_wait(9))
    assert not result.done
    assert ("updates" not in result.observation.result) == prevent
    assert result.info["case"]["revealed"] == ([] if prevent else ["worse"])
    assert "updates" not in env.step(_wait(1)).observation.result


def test_fatal_event_ends_environment_episode() -> None:
    case = _case()
    case["events"][0]["fatal"] = True
    env = _start(_task(case))
    step = env.step(_wait(8))
    assert step.done
    assert step.info["termination"] == "death"
    assert step.info["death"]["reason"] == "deterioration_timeout"
    assert step.observation.result["episode_over"] == step.info["death"]
    assert (
        step.observation.result["updates"][0]["text"]
        == "[fact:worse] The patient becomes unresponsive."
    )


@pytest.mark.parametrize("action", [EXAMINE, ASSESS, _wait(3)])
def test_minute_deadline_ends_unstabilized_case(action: ToolCall) -> None:
    env = _start(_task(_case(stabilize_within_minutes=3)))
    assert not env.step(_wait(2)).done
    result = env.step(action)
    assert result.done
    assert result.info["death"] == {
        "reason": "unstable_not_stabilized",
        "detail": "no stabilization within 3 minutes",
    }


def test_stabilization_at_deadline_and_custom_phases() -> None:
    task = _task(_case(stabilize_within=1, stabilize_within_minutes=7))
    assert task.case is not None
    assert acquisition_phase(task.case.facts[0], task.case.phase_order) == 1
    env = _start(task)
    for _ in range(2):
        assert not env.step(EXAMINE).done
    result = env.step(STABILIZE)
    assert result.observation.result["clock"] == "2027-01-01T00:12:00Z"
    assert "updates" not in result.observation.result
    assert not result.done
    assert env.step(ASSESS).observation.result["phase"] == "management"
    assert env.step(ASSESS).observation.result["phase"] == "complete"
    assert "no open phase" in env.step(EXAMINE).observation.result["error"]


def _image_case(reference: str = IMAGE) -> dict[str, Any]:
    case = _case(unstable=False)
    case["presentation"]["prior_records"] = [
        {"id": "prior-tracing", "description": "Earlier tracing"}
    ]
    case["facts"] = [
        {
            "id": fact_id,
            "source": source,
            "topics": [topic],
            "phase": "stabilization",
            "value": f"{fact_id.capitalize()} image available.",
            "image_ref": reference,
        }
        for fact_id, source, topic in (
            ("tracing", "order_test", "G0403"),
            ("strip", "event", "decline"),
            ("exam", "examine", "cardiovascular"),
            ("prior", "review_prior", "prior-tracing"),
        )
    ]
    case["events"] = [{"id": "decline", "at_minutes": 4, "fact": "strip"}]
    return case


def test_image_reveals_are_deduplicated_and_replayable() -> None:
    task = _task(_image_case(), modality="image")
    submit = Submit(answer={"diagnosis": "R53.1"})
    actions = (ORDER, _wait(2), EXAMINE, REVIEW, EXAMINE, submit)
    env = _start(task)
    observations = [env.step(action).observation for action in actions]
    order, delivery, exam, prior, repeat, _ = observations
    assert order.image_refs == repeat.image_refs == ()
    assert "images" not in order.result and "images" not in repeat.result
    assert delivery.image_refs == exam.image_refs == prior.image_refs == (IMAGE,)
    assert delivery.result["updates"] == [
        {
            "type": "result",
            "code": "G0403",
            "at": "2027-01-01T00:04:00Z",
            "text": "[fact:tracing] Tracing image available.",
            "image_ref": IMAGE,
        },
        {
            "type": "event",
            "at": "2027-01-01T00:04:00Z",
            "text": "[fact:strip] Strip image available.",
            "image_ref": IMAGE,
        },
    ]
    assert exam.result["findings"] == [
        {
            "system": "cardiovascular",
            "finding": "[fact:exam] Exam image available.",
            "image_ref": IMAGE,
        }
    ]
    assert prior.result["contents"] == [
        {"text": "[fact:prior] Prior image available.", "image_ref": IMAGE}
    ]
    repeated = _start(task)
    assert [repeated.step(action).observation for action in actions] == observations
    assert repeated.trajectory.to_jsonl() == env.trajectory.to_jsonl()
    assert replay(task, 4, env.trajectory, require_all_actions=True) == env.score()


@pytest.mark.parametrize("private", [False, True])
def test_runner_attaches_case_images_without_replacing_tool_json(
    tmp_path: Path, private: bool
) -> None:
    image = read_task_image(IMAGE)
    if private:
        (tmp_path / "tracing.png").write_bytes(image)
    reference = "private/tasks/tracing.png" if private else IMAGE
    task = _task(_image_case(reference), modality="image", split="private" if private else "public")
    uri = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    content = [
        {"type": "text", "text": "Clinical images:"},
        {"type": "image_url", "image_url": {"url": uri}},
    ]

    class CaseModel(FakeModel):
        def respond(self, messages):
            if any(message.content == content for message in messages):
                actions = [("submit", {"answer": {"diagnosis": "R53.1"}})]
            else:
                actions = [(action.name, action.arguments) for action in (ASSESS, ORDER, _wait(2))]
            return assistant_message(
                actions, cost=0, provider=None, input_tokens=1, output_tokens=1
            )

    result = run_episode(task, model_config(tasks_dir=tmp_path), model=CaseModel())
    assert result.status == "scored", result.error
    message_index = next(
        i for i, message in enumerate(result.messages) if message["content"] == content
    )
    assert result.messages[message_index]["role"] == "user"
    tool_message = result.messages[message_index - 1]
    assert tool_message["role"] == "tool"
    assert json.loads(tool_message["content"])["result"]["images"] == [reference]
    assert "data:image/" not in json.dumps(result.trajectory)


def test_openenv_attaches_revealed_case_image() -> None:
    pytest.importorskip("openenv")
    adapter = import_module("charcot_gym.openenv_adapter")
    task = _task(_image_case(), modality="image")
    env = adapter.ClinicalOpenEnv([task])
    assert env.reset().images == []
    env.step(
        adapter.ClinicalAction(
            call=adapter.ToolAction(type="tool", name=ASSESS.name, arguments=ASSESS.arguments)
        )
    )
    observation = env.step(
        adapter.ClinicalAction(
            call=adapter.ToolAction(type="tool", name=EXAMINE.name, arguments=EXAMINE.arguments)
        )
    )
    assert observation.result["images"] == [IMAGE]
    assert base64.b64decode(observation.images[0].partition(",")[2]) == read_task_image(IMAGE)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"actions": []}, "unknown preventing action"),
        ({"phases": ()}, "at least two unique phases"),
        ({"phases": ("triage", "triage")}, "at least two unique phases"),
        ({"phases": ("triage", "management")}, "fact worse has a phase outside"),
        ({"stabilize_within_minutes": 0}, "greater than 0"),
    ],
)
def test_invalid_case_settings_are_rejected(overrides: dict[str, Any], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        ClinicalCase.model_validate(_case(**overrides))


def test_invalid_image_reference_and_modality_are_rejected() -> None:
    with pytest.raises(ValidationError, match="image_ref"):
        ClinicalCase.model_validate(_image_case("elsewhere/tracing.png"))
    with pytest.raises(ValidationError, match="case image facts require image modality"):
        _task(_image_case())
