from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from care_panel_fixtures import panel_task

from charcot_gym import cli
from charcot_gym.task import Task, load_tasks
from charcot_gym.viz import render
from charcot_gym.viz.timeline import Interval, Point, project_tasks
from charcot_gym.viz.trace import Lane, project_run

SECRET = "synthetic-secret-payload"


def entry(
    name: str, minute: int, delivered: int | None, session: int, event: str | None, **info: Any
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "action": {"type": "tool", "name": name, "arguments": {"text": SECRET}},
        "observation_hash": SECRET,
        "info": {"panel": {"minute": minute, "delivered_at": delivered}, "error": SECRET, **info},
        "session_index": session,
    }
    if event is not None:
        record["event_id"] = event
    return record


def write_run(
    root: Path,
    episodes: list[dict[str, Any]],
    trajectories: dict[str, dict[str, Any]],
    split: str = "public",
) -> Path:
    (root / "trajectories").mkdir(parents=True)
    (root / "summary.json").write_text(json.dumps({"split": split}))
    (root / "episodes.jsonl").write_text("".join(json.dumps(item) + "\n" for item in episodes))
    for name, payload in trajectories.items():
        (root / "trajectories" / name).write_text(json.dumps(payload))
    return root


def episode(task_id: str, attempt: int = 1, **fields: Any) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "attempt": attempt,
        "status": "scored",
        "passed": True,
        "trajectory_path": f"trajectories/{task_id}-attempt-{attempt}.json",
        "checks": [{"message": SECRET}],
        "error": SECRET,
        **fields,
    }


def panel_run(root: Path) -> Path:
    trajectory = [
        entry("fhir_search", 5, 5, 0, "result"),
        entry("fhir_create", 5, 5, 0, "result"),
        entry("sleep_until_next_event", 5, 5, 0, "result", session_end="sleep"),
        entry("fhir_read", 90, None, 1, None),
    ]
    payload = {
        "trajectory": trajectory,
        "messages": [{"role": "user", "content": SECRET}],
        "session_ends": [
            {"session_index": 0, "reason": "sleep_until_next_event"},
            {"session_index": 2, "reason": "horizon"},
        ],
        "error": SECRET,
    }
    return write_run(
        root,
        [episode("fixture-care-panel")],
        {"fixture-care-panel-attempt-1.json": payload},
    )


def test_trace_reads_only_allowlisted_fields(tmp_path: Path) -> None:
    (lane,) = project_run(panel_run(tmp_path), [panel_task()])
    assert SECRET not in repr(lane)
    assert lane.axis == "minute"
    assert lane.outcome == "pass"
    assert [mark.category for mark in lane.actions] == ["read", "write", "clock", "read"]
    assert [(mark.x, mark.slot) for mark in lane.actions] == [(5, 0), (5, 1), (5, 2), (90, 0)]
    assert [(end.x, end.reason) for end in lane.session_ends] == [(5, "sleep_until_next_event")]


def test_trace_deadline_uses_recorded_delivery_and_window(tmp_path: Path) -> None:
    (lane,) = project_run(panel_run(tmp_path), [panel_task()])
    events = {mark.event_id: mark for mark in lane.events}
    # The event was scheduled at minute 0 but delivered at minute 5; the window is 1 minute.
    assert (events["result"].x, events["result"].deadlines) == (5, (6,))
    assert events["result"].delivered
    assert not events["note"].delivered and events["note"].deadlines == ()
    (reminder,) = [mark for mark in lane.events if mark.kind == "reminder"]
    assert (reminder.x, reminder.event_id) == (90, None)


@pytest.mark.parametrize(
    ("split", "task_id", "path"),
    [
        ("private", "fixture-care-panel", None),
        ("public", "unknown-task", None),
        ("public", "fixture-care-panel", "../../outside.json"),
    ],
)
def test_trace_refuses_private_or_untrusted_runs(
    tmp_path: Path, split: str, task_id: str, path: str | None
) -> None:
    (tmp_path / "outside.json").write_text(json.dumps({"trajectory": []}))
    record = episode(task_id)
    if path is not None:
        record["trajectory_path"] = f"trajectories/{path}"
    run = write_run(tmp_path / "run", [record], {}, split=split)
    with pytest.raises(ValueError):
        project_run(run, [panel_task()])


def test_trace_refuses_tasks_that_are_not_public(tmp_path: Path) -> None:
    private = panel_task().model_copy(update={"split": "private"})
    with pytest.raises(ValueError, match="not a known public task"):
        project_run(panel_run(tmp_path), [private])


def test_trace_without_clock_uses_steps_and_keeps_errored_attempts(tmp_path: Path) -> None:
    task = next(
        task
        for task in load_tasks()
        if task.split == "public" and task.panel is None and task.case is None
    )
    trajectory = [
        {"action": {"type": "tool", "name": "fhir_read"}, "observation_hash": "x", "info": {}},
        {"action": {"type": "submit"}, "observation_hash": "x", "info": {}},
    ]
    run = write_run(
        tmp_path,
        [
            episode(task.id, passed=False),
            episode(task.id, attempt=2, status="errored", passed=None, trajectory_path=None),
            episode(task.id, attempt=3, status="not_supported", passed=None, trajectory_path=None),
        ],
        {f"{task.id}-attempt-1.json": {"trajectory": trajectory}},
    )
    first, second, third = project_run(run, [task])
    assert (first.axis, first.outcome) == ("step", "fail")
    assert [(mark.x, mark.category) for mark in first.actions] == [(1, "read"), (2, "submit")]
    assert (second.outcome, second.actions, second.events) == ("errored", (), ())
    assert third.outcome == "not_supported"


def timeline_task() -> Task:
    task = panel_task()
    assert task.panel is not None
    patient = {"reference": "Patient/fixture-a"}
    history = [
        {"resourceType": "Patient", "id": "fixture-a"},
        {
            "resourceType": "Encounter",
            "id": "closed",
            "subject": patient,
            "actualPeriod": {"start": "2030-03-01T10:00:00-03:00", "end": "2030-03-02"},
        },
        {
            "resourceType": "Encounter",
            "id": "open",
            "subject": patient,
            "actualPeriod": {"start": "2030-03-05T08:00:00Z"},
        },
        {
            "resourceType": "Observation",
            "id": "lab",
            "subject": patient,
            "effectiveDateTime": "2030-01-01",
        },
        {
            "resourceType": "Observation",
            "id": "lab",
            "subject": patient,
            "effectiveDateTime": "2030-02",
        },
        {
            "resourceType": "MedicationRequest",
            "id": "order",
            "subject": patient,
            "authoredOn": "2030-02-10",
            "status": "active",
        },
        {
            "resourceType": "Procedure",
            "id": "proc",
            "subject": patient,
            "occurrencePeriod": {"start": "2030-02-11T09:00:00Z", "end": "2030-02-11T10:00:00Z"},
        },
    ]
    future = {
        "resourceType": "ServiceRequest",
        "id": "referral",
        "subject": patient,
        "occurrenceDateTime": "2030-04-02T12:00:00+02:00",
    }
    event = task.panel.events[0].model_copy(update={"resources": (future,)})
    panel = task.panel.model_copy(update={"events": (event,)})
    bundle = {"resourceType": "Bundle", "entry": [{"resource": item} for item in history]}
    return task.model_copy(update={"initial_state": bundle, "panel": panel})


def test_timeline_applies_fhir_interval_rules() -> None:
    (timeline,) = project_tasks(["fixture-care-panel"], [timeline_task()])
    (lane,) = timeline.lanes
    assert lane.patient == "fixture-a"
    assert lane.intervals == (
        Interval(
            "procedure",
            datetime(2030, 2, 11, 9, tzinfo=UTC),
            datetime(2030, 2, 11, 10, tzinfo=UTC),
            "history",
        ),
        Interval(
            "encounter",
            datetime(2030, 3, 1, 13, tzinfo=UTC),
            datetime(2030, 3, 2, 23, 59, 59, 999999, tzinfo=UTC),
            "history",
        ),
    )
    assert lane.points == (
        Point("observation", datetime(2030, 2, 1, tzinfo=UTC), "history"),
        Point("medication_order", datetime(2030, 2, 10, tzinfo=UTC), "history"),
        Point("encounter", datetime(2030, 3, 5, 8, tzinfo=UTC), "history"),
        Point("service_request", datetime(2030, 4, 2, 10, tzinfo=UTC), "panel"),
    )


@pytest.mark.parametrize("authored_on", ["2030-02-10", "2030-02-12"])
def test_timeline_keeps_history_for_orders_updated_during_panel(authored_on: str) -> None:
    task = timeline_task()
    assert task.panel is not None
    (event,) = task.panel.events
    original = next(
        entry["resource"]
        for entry in task.initial_state["entry"]
        if entry["resource"]["resourceType"] == "MedicationRequest"
    )
    updated = original | {"status": "stopped", "authoredOn": authored_on}
    event = event.model_copy(update={"resources": (*event.resources, updated)})
    panel = task.panel.model_copy(update={"events": (event,)})

    (timeline,) = project_tasks([task.id], [task.model_copy(update={"panel": panel})])
    (lane,) = timeline.lanes
    expected_at = datetime.fromisoformat(authored_on).replace(tzinfo=UTC)
    assert [point for point in lane.points if point.kind == "medication_order"] == [
        Point("medication_order", expected_at, "history")
    ]


def test_timeline_refuses_unknown_tasks() -> None:
    with pytest.raises(ValueError, match="not a known public task: missing"):
        project_tasks(["fixture-care-panel", "missing"], [timeline_task()])


@pytest.mark.parametrize(
    ("count", "names", "sizes"),
    [
        (50, ["trace.svg"], [50]),
        (101, ["trace-1.svg", "trace-2.svg", "trace-3.svg"], [50, 50, 1]),
    ],
)
def test_trace_pagination_keeps_each_lane_once(
    tmp_path: Path, count: int, names: list[str], sizes: list[int]
) -> None:
    lanes = [
        Lane("fixture", attempt, "step", "pass", (), (), ()) for attempt in range(1, count + 1)
    ]
    pages = list(render._trace_pages(lanes, tmp_path / "trace.svg"))
    assert [path for path, _ in pages] == [tmp_path / name for name in names]
    assert [len(page) for _, page in pages] == sizes
    assert [lane for _, page in pages for lane in page] == lanes


def test_plot_commands_write_images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "load_tasks", lambda: [timeline_task()])
    run = panel_run(tmp_path / "run")
    assert cli.main(["plot", "trace", str(run), "--out", str(tmp_path / "trace.svg")]) == 0
    out = tmp_path / "timeline.png"
    assert cli.main(["plot", "timeline", "--task", "fixture-care-panel", "--out", str(out)]) == 0
    assert (tmp_path / "trace.svg").stat().st_size > 0 and out.stat().st_size > 0


def test_plot_trace_prints_numbered_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    task = panel_task()
    monkeypatch.setattr(cli, "load_tasks", lambda: [task])
    monkeypatch.setattr(render, "_TRACE_LANES_PER_PAGE", 2)
    run = write_run(
        tmp_path / "run",
        [episode(task.id, attempt, trajectory_path=None) for attempt in range(1, 4)],
        {},
    )
    assert cli.main(["plot", "trace", str(run)]) == 0
    paths = [run / "trace-1.png", run / "trace-2.png"]
    assert capsys.readouterr().out.splitlines() == [str(path) for path in paths]
    assert sorted(run.glob("*.png")) == paths
    assert all(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for path in paths)


def test_plot_without_matplotlib_explains_the_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "matplotlib.figure", None)
    with pytest.raises(RuntimeError, match=r"charcot-gym\[viz\]"):
        render.render_timeline(
            project_tasks(["fixture-care-panel"], [timeline_task()]), tmp_path / "t.png"
        )
