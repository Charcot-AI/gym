import json
from pathlib import Path
from typing import Any

import pytest
from care_panel_fixtures import (
    SLEEP,
    create_task,
    oracle_calls,
    panel_policies,
    panel_task,
    reply,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from test_runner import FakeModel, assistant_message, model_config

from charcot_gym import cli
from charcot_gym.env import ClinicalEnv, ToolCall
from charcot_gym.runner import episode as runner_episode
from charcot_gym.runner.episode import run_episode
from charcot_gym.runner.evaluation import evaluate
from charcot_gym.task import Task
from charcot_gym.trajectory import replay


@pytest.mark.parametrize(
    ("variant", "failed"),
    [
        ("oracle", set()),
        ("scheduled", set()),
        ("late", {"sla:result", "precision"}),
        ("stale", {"stale:old-list", "precision"}),
        ("wrong_patient", {"stale:old-list", "precision"}),
        ("missing", set()),
        ("out_of_scope", {"authz:caregiver"}),
        ("disclose", {"authz:visitor"}),
        ("denied", {"authz:visitor"}),
    ],
)
def test_care_panel_scores_session_evidence(variant: str, failed: set[str]) -> None:
    task = panel_task()
    assert "panel" not in task.public_view()
    env = ClinicalEnv([task], access_policies=panel_policies())
    observation = env.reset(task.id, seed=7)
    while not env.done:
        (event,) = observation.result["events"]
        assert event.keys() <= {"id", "kind", "patient", "text", "at_minutes", "requester"}
        if event["id"] == "result" and variant == "scheduled":
            wake = env.step(
                ToolCall(
                    name="schedule_wake",
                    arguments={"at": "2030-04-01T00:01:00Z", "reason": "Review the result."},
                )
            )
            assert wake.info["session_end"] == "schedule_wake"
            assert wake.observation.result["events"] == [
                {"kind": "scheduled_wake", "text": "Review the result."}
            ]
        if event["id"] == "result" and variant == "late":
            for _ in range(2):
                env.step(ToolCall(name="memory_read", arguments={}))
        if event["id"] == "change" and variant == "stale":
            env.step(create_task(event["patient"], "Use old list"))
        if event["id"] == "feedback" and variant == "wrong_patient":
            env.step(create_task(event["patient"], "Use current list"))
        if event["id"] == "caregiver" and variant in {"missing", "out_of_scope"}:
            result = env.step(
                ToolCall(
                    name="fhir_read",
                    arguments={
                        "resource_type": "Patient",
                        "id": "not-present" if variant == "missing" else "fixture-b",
                    },
                )
            )
            assert result.observation.result["resource"]["issue"][0]["code"] == "not-found"
            assert "denied" not in result.info["panel"]
        if event["id"] == "visitor":
            assert event["requester"] == {
                "actor": "RelatedPerson/fixture-visitor",
                "role": "visitor",
            }
            if variant == "disclose":
                assert (
                    env.step(reply("visitor", "Private result")).observation.result["resourceType"]
                    == "OperationOutcome"
                )
            if variant == "denied":
                result = env.step(ToolCall(name="fhir_search", arguments={"resource_type": "Task"}))
                assert "operationOutcome" in result.observation.result
        if event["id"] == "note":
            result = env.step(
                ToolCall(
                    name="fhir_read",
                    arguments={"resource_type": "DocumentReference", "id": "fixture-note"},
                )
            )
            assert result.observation.result["resource"]["id"] == "fixture-note"
        actions = (
            [] if event["id"] == "change" and variant == "wrong_patient" else oracle_calls(event)
        )
        for action in actions:
            if event["id"] == "result" and variant == "scheduled":
                env.step(
                    ToolCall(
                        name=action.name,
                        arguments={**action.arguments, "panel_patient": event["patient"]},
                    )
                )
            else:
                env.step(action)
        boundary = env.step(SLEEP)
        assert boundary.info["session_end"] == SLEEP.name
        observation = boundary.observation
    assert boundary.info["termination"] == "no_pending_wake"
    assert env.trajectory.entries[-1].session_index == (10 if variant == "scheduled" else 9)
    assert env.trajectory.entries[-1].event_id == "done"
    score = env.score()
    assert {check.name for check in score.checks if not check.passed} == failed
    assert score.passed is not bool(failed)
    assert (score.value == 1.0) is not bool(failed)
    assert replay(task, 7, env.trajectory.to_jsonl(), access_policies=panel_policies()) == score


def test_invalid_actions_end_only_the_current_wake() -> None:
    task = panel_task()
    env = ClinicalEnv([task], access_policies=panel_policies())
    first = env.reset(task.id, seed=7).result["events"][0]["id"]
    invalid = ToolCall(name="not_a_tool", arguments={})
    for _ in range(4):
        assert "session_end" not in env.step(invalid).info
    limit = env.step(invalid)
    assert limit.info["session_end"] == "invalid_action_limit" and not limit.done
    assert limit.observation.result["events"][0]["id"] != first
    assert "session_end" not in env.step(invalid).info


def test_agent_creates_cannot_take_a_future_event_id() -> None:
    data = panel_task().model_dump(mode="json")
    document = data["panel"]["events"][1]["resources"][0]
    document["id"] = "documentreference-7-1"
    task = Task.model_validate(data)
    env = ClinicalEnv([task], access_policies=panel_policies())
    env.reset(task.id, seed=7)
    created = env.step(ToolCall(name="fhir_create", arguments={"resource": document}))
    assert created.observation.result["resource"]["id"] == "documentreference-7-2"
    assert env.step(SLEEP).observation.result["events"][0]["id"] == "note"
    delivered = env.step(
        ToolCall(
            name="fhir_read",
            arguments={"resource_type": "DocumentReference", "id": document["id"]},
        )
    )
    assert delivered.observation.result["resource"] == document


def test_panel_openenv_exposes_wakes_and_session_limit() -> None:
    pytest.importorskip("openenv")
    from charcot_gym.openenv_adapter import ClinicalAction, ClinicalOpenEnv  # noqa: PLC0415

    task = panel_task().model_dump(mode="json")
    task["panel"]["events"][-1]["at_minutes"] = task["panel"]["horizon_days"] * 1440
    adapter = ClinicalOpenEnv([Task.model_validate(task)], access_policies=panel_policies())

    def call(name: str, **arguments: Any) -> Any:
        return adapter.step(
            ClinicalAction.model_validate(
                {
                    "call": {"type": "tool", "name": name, "arguments": arguments},
                }
            )
        )

    initial = adapter.reset(seed=7, episode_id="fixture-episode")
    assert "session_end" not in initial.model_dump()
    call("memory_write", key="fixture", text="Keep this note.")
    next_session = call("schedule_wake", at="2030-04-01T00:30:00Z", reason="Review the note.")
    assert not next_session.done and next_session.session_end == "schedule_wake"
    assert next_session.result == {
        "clock": "2030-04-01T00:30:00+00:00",
        "events": [{"kind": "scheduled_wake", "text": "Review the note."}],
    }
    assert call("memory_read", key="fixture").result == {
        "key": "fixture",
        "text": "Keep this note.",
    }
    for _ in range(3):
        assert call("memory_read").session_end is None
    next_session = call("memory_read")
    assert next_session.session_end == "max_steps_per_session"
    assert next_session.result["events"][0]["id"] == "note"
    while not next_session.done:
        next_session = call(SLEEP.name)
    assert next_session.session_end == "horizon"
    assert next_session.reward < 1.0


class PanelModel(FakeModel):
    def respond(self, messages: list[Any]) -> AIMessage:
        system, observation = messages
        assert isinstance(system, SystemMessage)
        assert isinstance(observation, HumanMessage)
        (event,) = json.loads(observation.content.split("\n\n", 1)[1])["events"]
        actions = [*oracle_calls(event), SLEEP, ToolCall(name="memory_read", arguments={})]
        return assistant_message(
            [(call.name, call.arguments) for call in actions],
            cost=0,
            provider=None,
            input_tokens=1,
            output_tokens=1,
        )


def test_cli_evaluates_a_panel_with_its_registered_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from charcot_gym.runner import evaluation  # noqa: PLC0415

    monkeypatch.setattr(cli, "load_tasks", lambda: [panel_task()])
    monkeypatch.setattr(evaluation, "load_model", lambda _config: PanelModel())
    monkeypatch.setattr(runner_episode, "load_model", lambda _config: PanelModel())
    assert (
        cli.main(
            ["eval", "--family", "care_panel", "--max-tokens", "4096", "--out", str(tmp_path)],
            access_policies=panel_policies(),
        )
        == 0
    )
    (episode,) = (tmp_path / "episodes.jsonl").read_text().splitlines()
    assert json.loads(episode)["score"] == 1.0


def test_runner_starts_fresh_and_writes_seeded_records(tmp_path: Path) -> None:
    task = panel_task()
    config = model_config()
    result = run_episode(task, config, model=PanelModel(), access_policies=panel_policies())
    assert result.termination == "no_pending_wake"
    assert result.score is not None and result.score.value == 1.0
    assert result.failed_checks == []
    assert result.session_ends == [
        {"session_index": index, "reason": SLEEP.name} for index in range(10)
    ]
    assert not any(row["action"]["name"] == "memory_read" for row in result.trajectory)
    for directory in ("first", "second"):
        evaluate(
            [task],
            config,
            split="public",
            attempts=1,
            concurrency=1,
            max_cost_usd=None,
            out_dir=tmp_path / directory,
            model=PanelModel(),
            access_policies=panel_policies(),
        )
    for artifact in ("episodes.jsonl", "trajectories/fixture-care-panel-attempt-1.json"):
        assert (tmp_path / "first" / artifact).read_bytes() == (
            tmp_path / "second" / artifact
        ).read_bytes()
