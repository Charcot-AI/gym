from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
from test_live import oracle_model, public_task
from test_play import reference_episode
from test_runner import model_config

import charcot_gym.play
from charcot_gym.play import Player, playthrough, render_html
from charcot_gym.play.live import LiveLog, play
from charcot_gym.runner.evaluation import evaluate
from charcot_gym.task import Task

PLAY = Path(charcot_gym.play.__file__).parent
# Wall-clock measurements differ between any two runs of the same episode.
MEASURED = {"wall_time_s", "latency_p50_s", "latency_p90_s"}
EVENT_FIELDS = {
    "opened": {"seq", "run", "type", "player", "attempt", "task", "stations", "frame", "images"},
    "thinking": {"seq", "run", "type", "turn"},
    "said": {"seq", "run", "type", "turn", "text", "reasoning"},
    "step": {"seq", "run", "type", "frame", "images"},
    "ended": {
        "seq",
        "run",
        "type",
        "status",
        "termination",
        "error",
        "score",
        "cost_usd",
        "usage",
        "wall_time_s",
        "turns",
        "tool_calls",
    },
    "closed": {"seq", "type"},
}
FRAME_FIELDS = {"action", "result", "info", "done", "place", "verb", "study"}


def without_measurements(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: without_measurements(item) for key, item in value.items() if key not in MEASURED
        }
    if isinstance(value, list):
        return [without_measurements(item) for item in value]
    return value


def run_files(root: Path) -> dict[str, bytes]:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            lines = path.read_text(encoding="utf-8").splitlines()
            records = lines if path.suffix == ".jsonl" else ["".join(lines)]
            files[path.relative_to(root).as_posix()] = "\n".join(
                json.dumps(without_measurements(json.loads(record)), sort_keys=True)
                for record in records
            ).encode()
    return files


def unwatched_run(task: Task, out: Path) -> dict[str, bytes]:
    evaluate(
        [task],
        model_config("fake"),
        split="public",
        difficulty=task.difficulty,
        modality=task.modality,
        attempts=1,
        concurrency=1,
        max_cost_usd=None,
        out_dir=out,
        model=oracle_model(task),
    )
    return run_files(out)


def watched_run(task: Task, out: Path) -> tuple[dict[str, bytes], list[dict[str, Any]]]:
    log = LiveLog(out / "events.jsonl")
    play([task], {"fake": model_config("fake")}, out, log, model=oracle_model(task))
    return run_files(out / "fake" / task.id), log.after(0)


def test_play_does_not_import_simulation_parameters() -> None:
    imported = set()
    for path in PLAY.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported |= {f"{node.module}.{alias.name}" for alias in node.names}

    assert not {name for name in imported if "world" in name.split(".")}


def test_showing_an_episode_leaves_task_trajectory_and_score_untouched() -> None:
    task = public_task("clinical_reasoning")
    env = reference_episode(task)
    before = (task.model_dump_json(), env.trajectory.to_jsonl(), env.score().model_dump_json())

    played = playthrough(task, env.trajectory, Player(kind="agent", name="reference"))
    render_html([played])

    assert (task.model_dump_json(), env.trajectory.to_jsonl()) == before[:2]
    assert played.score.model_dump_json() == env.score().model_dump_json() == before[2]


@pytest.mark.parametrize("family", ["claims", "clinical_reasoning", "care_panel"])
def test_watched_episode_saves_the_same_run_as_an_unwatched_one(
    family: str, tmp_path: Path
) -> None:
    task = public_task(family)

    unwatched = unwatched_run(task, tmp_path / "unwatched")
    watched, _ = watched_run(task, tmp_path / "watched")

    assert watched == unwatched
    assert any(name.startswith("trajectories/") for name in watched)


def test_live_log_holds_only_what_the_environment_reported(tmp_path: Path) -> None:
    _, events = watched_run(public_task("claims"), tmp_path)

    for event in events:
        assert set(event) <= EVENT_FIELDS[event["type"]]
        assert set(event.get("frame", ())) <= FRAME_FIELDS
