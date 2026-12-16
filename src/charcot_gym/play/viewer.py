"""Export playthroughs of public tasks as a self-contained HTML game view."""

from __future__ import annotations

import json
from base64 import b64encode
from collections.abc import Iterable, Mapping, Sequence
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
_TASK_KEYS = ("id", "family", "difficulty", "prompt", "max_steps")
_EMBEDDED = {
    "__INDOOR__": "indoor.png",
    "__URBAN__": "urban.png",
    "__TITLE_FONT__": "kenpixel.ttf",
    "__TEXT_FONT__": "m5x7.ttf",
}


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
        # An attempt that errored or was not supported has no score to show.
        if episode.get("task_id") == task.id and episode.get("status") == "scored"
    ]
    if not episodes:
        raise ValueError(f"{run_dir} has no scored attempt of {task.id}")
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


def scored_task_ids(run_dir: Path) -> list[str]:
    """Return the ids of the tasks with a scored attempt in a public run, in recorded order."""
    root = run_dir.resolve()
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if summary.get("split") != "public":
        raise ValueError("only public runs can be played back")
    lines = (root / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    episodes = (json.loads(line) for line in lines if line.strip())
    return _unique(str(item["task_id"]) for item in episodes if item.get("status") == "scored")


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


def render_html(
    playthroughs: Sequence[Playthrough], *, family_sizes: Mapping[str, int] | None = None
) -> str:
    """Return one HTML page that plays the given attempts, side by side within each task.

    ``family_sizes`` is the number of public tasks of each family, shown on the gym map.
    """
    if not playthroughs:
        raise ValueError("nothing to play")
    cases: dict[str, dict[str, Any]] = {}
    for played in playthroughs:
        task = played.task
        case = cases.setdefault(
            task["id"],
            {
                "task": {key: task[key] for key in _TASK_KEYS},
                "stations": [place(tool) for tool in task["tools"]],
                "runs": [],
            },
        )
        run = _run(played)
        case["runs"].append(run)
        case["stations"] += [frame["place"] for frame in run["frames"] if frame["place"]]
    for case in cases.values():
        case["stations"] = _unique(case["stations"])
    return _page({"counts": dict(family_sizes or {}), "cases": list(cases.values())})


def render_live_html(
    events_url: str = "/events", *, family_sizes: Mapping[str, int] | None = None
) -> str:
    """Return the page with no recorded attempt, to be filled from a live event stream."""
    return _page({"counts": dict(family_sizes or {}), "cases": [], "live": events_url})


def _page(data: dict[str, Any]) -> str:
    html = (_ASSETS / "viewer.html").read_text(encoding="utf-8")
    # "</" inside JSON would close the script element that carries it.
    payload = json.dumps({"scenes": scenes(), **data}, ensure_ascii=False).replace("</", "<\\/")
    for mark, name in _EMBEDDED.items():
        html = html.replace(mark, _base64(name))
    return html.replace("__DATA__", payload)


def scenes() -> dict[str, Any]:
    """Return every declared scene by name, the gym map included."""
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((_ASSETS / "scenes").glob("*.json"))
    }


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
