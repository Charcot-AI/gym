"""Project public run trajectories onto swimmer-plot lanes."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from charcot_gym.panel import SLAObjective
from charcot_gym.task import Task

Axis = Literal["minute", "step"]
Outcome = Literal["pass", "fail", "errored", "not_supported"]

ACTION_CATEGORIES = {
    "read": {
        "evidence_search",
        "fhir_read",
        "fhir_search",
        "healthplan_rules",
        "inbox_attachment_get",
        "inbox_get",
        "inbox_list",
        "list_codes",
        "memory_read",
        "portal_claim_status",
        "portal_eligibility",
        "portal_fee_schedule",
        "portal_plan_rules",
        "portal_prior_auth",
        "review_prior",
        "search_references",
        "terminology_search",
    },
    "write": {"fhir_create", "fhir_update", "memory_write", "record_assessment"},
    "message": {"ask_clinician", "ask_patient", "reply"},
    "clinical": {"clinical_score", "examine", "intervene", "order_test"},
    "clock": {"schedule_wake", "sleep_until_next_event", "wait"},
}
_CATEGORY = {name: category for category, names in ACTION_CATEGORIES.items() for name in names}


@dataclass(frozen=True)
class ActionMark:
    """One recorded action; slot separates actions recorded at the same position."""

    x: float
    category: str
    slot: int


@dataclass(frozen=True)
class EventMark:
    """A panel event or a reminder wake; deadlines exist only for delivered events."""

    x: float
    kind: str
    event_id: str | None
    delivered: bool
    deadlines: tuple[float, ...] = ()


@dataclass(frozen=True)
class SessionEnd:
    """The position of the last action of a session and why the session closed."""

    x: float
    reason: str


@dataclass(frozen=True)
class Lane:
    """One episode attempt of a public task."""

    task_id: str
    attempt: int
    axis: Axis
    outcome: Outcome
    actions: tuple[ActionMark, ...]
    events: tuple[EventMark, ...]
    session_ends: tuple[SessionEnd, ...]


@dataclass(frozen=True)
class _Step:
    """The allowlisted fields of one trajectory entry."""

    category: str
    x: float
    session: int | None
    event_id: str | None
    delivered_at: int | None


def project_run(run_dir: Path, public_tasks: Iterable[Task]) -> list[Lane]:
    """Read only allowlisted fields of a public run and return one lane per attempt."""
    root = run_dir.resolve()
    tasks = {task.id: task for task in public_tasks if task.split == "public"}
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if summary.get("split") != "public":
        raise ValueError("only public runs can be plotted")
    episodes = [
        {
            key: record.get(key)
            for key in ("task_id", "attempt", "status", "passed", "trajectory_path")
        }
        for record in map(json.loads, _lines(root / "episodes.jsonl"))
    ]
    if any(episode["task_id"] not in tasks for episode in episodes):
        raise ValueError("run contains a task that is not a known public task")
    lanes = [_lane(root, tasks[episode["task_id"]], episode) for episode in episodes]
    return sorted(lanes, key=lambda lane: (lane.task_id, lane.attempt))


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _lane(root: Path, task: Task, episode: Mapping[str, Any]) -> Lane:
    axis: Axis = "minute" if task.panel is not None or task.case is not None else "step"
    entries, ends = read_trajectory(root, episode["trajectory_path"])
    steps = [_step(task, index, entry) for index, entry in enumerate(entries, start=1)]
    seen: Counter[float] = Counter()
    actions = []
    for step in steps:
        actions.append(ActionMark(step.x, step.category, seen[step.x]))
        seen[step.x] += 1
    last_x = {step.session: step.x for step in steps if step.session is not None}
    session_ends = tuple(
        SessionEnd(last_x[index], reason) for index, reason in ends if index in last_x
    )
    outcome: Outcome
    if episode["status"] in {"errored", "not_supported"}:
        outcome = episode["status"]
    else:
        outcome = "pass" if episode["passed"] is True else "fail"
    return Lane(
        task_id=task.id,
        attempt=int(episode["attempt"]),
        axis=axis,
        outcome=outcome,
        actions=tuple(actions),
        events=_events(task, steps),
        session_ends=session_ends,
    )


def read_trajectory(
    root: Path, relative: Any
) -> tuple[list[Mapping[str, Any]], list[tuple[int, str]]]:
    """Return the entries and session ends of a trajectory file inside the run directory."""
    if relative is None:
        return [], []
    path = (root / str(relative)).resolve()
    if not path.is_relative_to(root):
        raise ValueError("trajectory path must stay inside the run directory")
    record = json.loads(path.read_text(encoding="utf-8"))
    ends = [
        (int(end["session_index"]), str(end["reason"])) for end in record.get("session_ends", [])
    ]
    return list(record.get("trajectory", [])), ends


def _step(task: Task, index: int, entry: Mapping[str, Any]) -> _Step:
    action = entry.get("action", {})
    kind = action.get("type")
    category = (
        _CATEGORY.get(str(action.get("name")), "other")
        if kind == "tool"
        else "submit"
        if kind == "submit"
        else "invalid"
    )
    info = entry.get("info", {})
    panel = info.get("panel", {}) if task.panel is not None else {}
    if task.panel is not None:
        x = float(panel["minute"])
    elif task.case is not None:
        x = _minutes_between(task.case.start, info["case"]["clock"])
    else:
        x = float(index)
    delivered = panel.get("delivered_at")
    return _Step(
        category=category,
        x=x,
        session=entry.get("session_index"),
        event_id=entry.get("event_id"),
        delivered_at=int(delivered) if delivered is not None else None,
    )


def _minutes_between(start: str, clock: str) -> float:
    elapsed = datetime.fromisoformat(clock) - datetime.fromisoformat(start)
    return elapsed.total_seconds() / 60


def _events(task: Task, steps: Sequence[_Step]) -> tuple[EventMark, ...]:
    if task.panel is None:
        return ()
    delivered: dict[str, int] = {}
    reminders: dict[int, float] = {}
    for step in steps:
        if step.event_id is not None and step.delivered_at is not None:
            delivered.setdefault(step.event_id, step.delivered_at)
        elif step.event_id is None and step.session is not None:
            reminders.setdefault(step.session, step.x)
    windows: dict[str, list[int]] = {}
    for objective in task.panel.objectives:
        if isinstance(objective, SLAObjective):
            windows.setdefault(objective.event_id, []).append(objective.within_minutes)
    marks = []
    for event in task.panel.events:
        at = delivered.get(event.id)
        if at is None:
            # Undelivered events keep their schedule but carry no deadline.
            marks.append(EventMark(float(event.at_minutes), event.kind, event.id, False))
            continue
        deadlines = tuple(float(at + within) for within in windows.get(event.id, ()))
        marks.append(EventMark(float(at), event.kind, event.id, True, deadlines))
    marks.extend(EventMark(x, "reminder", None, True) for x in reminders.values())
    return tuple(sorted(marks, key=lambda mark: mark.x))
