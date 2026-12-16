"""Export playthroughs of one public task as a self-contained HTML game view."""

from __future__ import annotations

import json
from base64 import b64encode
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from charcot_gym.env import ClinicalEnv, Submit
from charcot_gym.play.frames import Player, Playthrough, playthrough
from charcot_gym.play.stage import place, verb
from charcot_gym.task import Task
from charcot_gym.tasks.reference import oracle_answer, oracle_turns
from charcot_gym.trajectory import Trajectory, TrajectoryEntry
from charcot_gym.viz.trace import read_trajectory

_ASSETS = Path(__file__).parent


def load_run(run_dir: Path, task: Task, *, tasks_dir: Path | None = None) -> list[Playthrough]:
    """Return one playthrough per recorded attempt of a task in a public run."""
    root = run_dir.resolve()
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if summary.get("split") != "public":
        raise ValueError("only public runs can be played back")
    model = str(summary.get("model") or root.name)
    lines = (root / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    episodes = [
        episode
        for episode in (json.loads(line) for line in lines if line.strip())
        if episode.get("task_id") == task.id
    ]
    if not episodes:
        raise ValueError(f"{run_dir} has no attempt of {task.id}")
    # An attempt that errored or was not supported has no score to show.
    unscored = [str(item["attempt"]) for item in episodes if item.get("status") != "scored"]
    if unscored:
        raise ValueError(f"{run_dir} has attempts of {task.id} without a score: {unscored}")
    played = []
    for episode in sorted(episodes, key=lambda item: int(item["attempt"])):
        entries, _ = read_trajectory(root, episode["trajectory_path"])
        name = model if len(episodes) == 1 else f"{model} #{episode['attempt']}"
        played.append(
            playthrough(
                task,
                Trajectory(TrajectoryEntry.model_validate(entry) for entry in entries),
                Player(kind="agent", name=name),
                tasks_dir=tasks_dir,
            )
        )
    return played


def reference_playthrough(task: Task, *, tasks_dir: Path | None = None) -> Playthrough:
    """Play the reference solution of a public task."""
    environment = ClinicalEnv([task], tasks_dir=tasks_dir)
    environment.reset(task.id, seed=task.seed)
    for turn, calls in enumerate(oracle_turns(task)):
        for call in calls:
            if not environment.done:
                environment.step(call, assistant_turn=turn)
    if not environment.done:
        environment.step(Submit(answer=oracle_answer(task)))
    player = Player(kind="agent", name="Reference solution")
    return playthrough(task, environment.trajectory, player, tasks_dir=tasks_dir)


def render_html(playthroughs: Sequence[Playthrough]) -> str:
    """Return one HTML page that plays the given attempts side by side."""
    if not playthroughs:
        raise ValueError("nothing to play")
    task = playthroughs[0].task
    if any(played.task["id"] != task["id"] for played in playthroughs):
        raise ValueError("all playthroughs must be of the same task")
    runs = [_run(played) for played in playthroughs]
    used = [frame["place"] for run in runs for frame in run["frames"] if frame["place"]]
    data = {
        "task": {key: task[key] for key in ("id", "family", "difficulty", "prompt", "max_steps")},
        "stations": _unique([*(place(tool) for tool in task["tools"]), *used]),
        "runs": runs,
    }
    html = (_ASSETS / "viewer.html").read_text(encoding="utf-8")
    # "</" inside JSON would close the script element that carries it.
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return (
        html.replace("__SPRITES__", _base64("sprites.png"))
        .replace("__FONT__", _base64("kenpixel.ttf"))
        .replace("__DATA__", payload)
    )


def _run(played: Playthrough) -> dict[str, Any]:
    frames = []
    for frame in played.frames:
        tool = frame.action.get("name") if frame.action and frame.action["type"] == "tool" else None
        frames.append(
            {
                **frame.model_dump(mode="json"),
                "place": place(tool) if tool else None,
                "verb": verb(tool) if tool else None,
            }
        )
    return {
        "player": played.player.model_dump(mode="json"),
        "frames": frames,
        "score": played.score.model_dump(mode="json"),
    }


def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _base64(name: str) -> str:
    return b64encode((_ASSETS / name).read_bytes()).decode("ascii")
