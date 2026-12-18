import json
from datetime import datetime, timedelta
from importlib import metadata
from pathlib import Path
from typing import Any

import csp
import pytest
from care_panel_fixtures import SLEEP, panel_policies, panel_task
from care_panel_policies import POLICIES, run_panel_policy

from charcot_gym import ClinicalEnv, Task, ToolCall, load_tasks, panel_dataset
from charcot_gym.env import StepResult
from charcot_gym.manifest import build_manifest
from charcot_gym.panel_dataset import GYM_FILE, PanelHistory, write_panel_dataset

PANELS = Path(panel_dataset.__file__).parent / "tasks" / "care_panel"
TASKS = {task.id: task for task in load_tasks() if task.panel is not None}
# The grader reads the panel references from Gym's evidence snapshot, not from the dataset.
GYM_ONLY = {"Evidence", "Citation"}


class ChartCheckingEnv(ClinicalEnv):
    """Compare the chart before each action with the dataset at the recorded cutoff."""

    def __init__(self, task: Task, directory: Path, **options: Any) -> None:
        super().__init__([task], **options)
        self.history = csp.Source(directory)
        self.written: set[str] = set()
        self.cutoffs: list[tuple[str, datetime]] = []
        self._cutoff: dict[str, str] = {}
        self._readable: dict[str, Any] = {}

    def step(self, action: Any, *, assistant_turn: int | None = None) -> StepResult:
        assert self._store is not None and self._panel is not None
        chart = {
            f"{resource['resourceType']}/{resource['id']}": resource
            for entry in self._store.snapshot()["entry"]
            if (resource := entry["resource"])["resourceType"] not in GYM_ONLY
        }
        clock = self._panel.now()
        result = super().step(action, assistant_turn=assistant_turn)
        if "csp" in result.info:
            self._cutoff = result.info["csp"]
            self.cutoffs.append((self._cutoff["asOf"], clock))
            snapshot, receipt = csp.query({"asOf": self._cutoff["asOf"]}, self.history)
            assert receipt["snapshotDigest"] == self._cutoff["snapshotDigest"]
            self._readable = {item["reference"]: item["content"] for item in snapshot["items"]}
        readable = self._readable
        assert {key: chart[key] for key in chart if key not in self.written} == {
            key: readable[key] for key in readable if key not in self.written
        }
        if resource := result.info["panel"].get("resource"):
            self.written.add(f"{resource['resourceType']}/{resource['id']}")
        return result


def _edited(change: Any) -> Task:
    data = panel_task().model_dump(mode="json")
    change(data)
    return Task.model_validate(data)


def _reloaded(task: Task, root: Path) -> Task:
    write_panel_dataset(task, root / task.family / task.id)
    (loaded,) = load_tasks(root)
    return loaded


def test_public_panels_load_from_their_datasets_with_the_published_task_set() -> None:
    assert len(TASKS) == 60
    assert not list(PANELS.glob("*.json"))
    assert build_manifest(TASKS.values())["task_set_hashes"] == {
        "public": "e8a041fa7d2f13d062ccef281384c999cd00c1fed599ab2367ded6cf65ca8944"
    }


def test_care_panel_in_a_task_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "care_panel" / "fixture-care-panel.json"
    path.parent.mkdir()
    path.write_text(panel_task().model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="fixture-care-panel must be a dataset directory"):
        load_tasks(tmp_path)


@pytest.mark.parametrize("policy", POLICIES)
def test_each_session_records_one_receipt(policy: str) -> None:
    task = next(iter(TASKS.values()))
    env = ClinicalEnv([task])
    run_panel_policy(task, policy, env)
    sessions = [entry.session_index for entry in env.trajectory.entries]
    recorded = [entry.session_index for entry in env.trajectory.entries if "csp" in entry.info]
    assert recorded == sorted(set(sessions))


@pytest.mark.parametrize("task_id", TASKS)
def test_chart_equals_the_dataset_at_each_recorded_cutoff(task_id: str) -> None:
    task = TASKS[task_id]
    env = ChartCheckingEnv(task, PANELS / task_id)
    assert run_panel_policy(task, "diligent", env).value == 1.0
    assert task.panel is not None
    assert len(env.cutoffs) == len(task.panel.events)
    recorded = {
        entry.event_id: entry.info["csp"]["snapshotDigest"]
        for entry in env.trajectory.entries
        if "csp" in entry.info
    }
    sampled = {
        sample["id"]: csp.query(sample["request"], env.history)[1]["snapshotDigest"]
        for sample in env.history.samples
    }
    assert sampled == recorded


def test_cutoff_is_the_last_delivered_event_when_the_clock_has_passed_the_next() -> None:
    task_id = next(iter(TASKS))
    panel = TASKS[task_id].panel
    assert panel is not None
    first, second, third = sorted(panel.events, key=lambda event: event.at_minutes)[:3]
    env = ChartCheckingEnv(TASKS[task_id], PANELS / task_id)
    env.reset(task_id, seed=TASKS[task_id].seed)
    wake = panel.start + timedelta(minutes=second.at_minutes - 2)
    env.step(ToolCall(name="schedule_wake", arguments={"at": wake.isoformat(), "reason": "early"}))
    # The reminder opens a session that is still running when the second event is due.
    for _ in range(4):
        env.step(ToolCall(name="memory_read", arguments={}))
    env.step(SLEEP)
    env.step(SLEEP)

    def instant(minutes: int) -> str:
        return (panel.start + timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z")

    (_, _), (reminder_cutoff, _), (second_cutoff, clock) = env.cutoffs
    assert reminder_cutoff == instant(first.at_minutes)
    assert second_cutoff == instant(second.at_minutes)
    assert clock > panel.start + timedelta(minutes=second.at_minutes)
    assert second.at_minutes < third.at_minutes


def test_receipts_are_stable_across_loads_and_rewrites(tmp_path: Path) -> None:
    task = next(iter(TASKS.values()))
    assert task.panel is not None
    minutes = [0, *(event.at_minutes for event in task.panel.events)]
    histories = [PanelHistory(task), PanelHistory(task), PanelHistory(_reloaded(task, tmp_path))]
    receipts = [[history.receipt(minute) for minute in minutes] for history in histories]
    assert receipts[0] == receipts[1] == receipts[2]
    assert len({receipt["snapshotDigest"] for receipt in receipts[0]}) > 1


def test_panel_written_to_a_dataset_loads_as_the_same_task(tmp_path: Path) -> None:
    task = panel_task()
    assert _reloaded(task, tmp_path) == task


def test_dataset_with_reordered_item_keys_loads_as_the_same_task(tmp_path: Path) -> None:
    task = panel_task()
    directory = tmp_path / task.family / task.id
    write_panel_dataset(task, directory)
    path = directory / "items" / "items.jsonl"
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    reordered = [dict(reversed(line.items())) for line in lines]
    path.write_text("".join(json.dumps(line) + "\n" for line in reordered), encoding="utf-8")
    assert load_tasks(tmp_path) == [task]


def test_task_that_declares_assumed_times_marks_every_item(tmp_path: Path) -> None:
    def declare(data: dict[str, Any]) -> None:
        data["metadata"]["availability"] = "assumed"

    task = _edited(declare)
    assert _reloaded(task, tmp_path) == task
    directory = tmp_path / task.family / task.id
    env = ChartCheckingEnv(task, directory, access_policies=panel_policies())
    env.reset(task.id, seed=task.seed)
    while not env.done:
        env.step(SLEEP)
    assert task.panel is not None
    assert len(env.cutoffs) == len(task.panel.events)
    snapshot, _ = csp.query({"asOf": env.history.cut}, env.history)
    assert {item.get("availability") for item in snapshot["items"]} == {"assumed"}
    undeclared = PanelHistory(panel_task()).receipt(60)
    assert PanelHistory(task).receipt(60)["snapshotDigest"] != undeclared["snapshotDigest"]


def test_task_with_an_unknown_availability_is_refused() -> None:
    def declare(data: dict[str, Any]) -> None:
        data["metadata"]["availability"] = "guessed"

    with pytest.raises(ValueError, match="unsupported care panel availability: guessed"):
        PanelHistory(_edited(declare))


@pytest.mark.parametrize("owners", [["csp"], ["clinical-state", "csp"], None])
def test_panels_refuse_another_csp_module(
    monkeypatch: pytest.MonkeyPatch, owners: list[str] | None
) -> None:
    monkeypatch.setattr(metadata, "packages_distributions", lambda: {"csp": owners})
    panel_dataset._protocol.cache_clear()
    with pytest.raises(RuntimeError, match="clinical-state"):
        PanelHistory(panel_task())
    panel_dataset._protocol.cache_clear()


@pytest.mark.parametrize("resource_id", ["fixture-note", "fixture-other-note"])
def test_later_event_that_delivers_in_a_shared_minute_is_refused(resource_id: str) -> None:
    def share_minute(data: dict[str, Any]) -> None:
        note, message = data["panel"]["events"][1:3]
        message["at_minutes"] = note["at_minutes"]
        message["resources"] = [{**note["resources"][0], "id": resource_id}]

    task = _edited(share_minute)
    with pytest.raises(ValueError, match="event caregiver delivers resources at panel minute 60"):
        PanelHistory(task)
    with pytest.raises(ValueError, match="event caregiver delivers resources at panel minute 60"):
        ClinicalEnv([task], access_policies=panel_policies()).reset(task.id)


def test_two_versions_of_a_resource_at_one_minute_are_refused() -> None:
    def change_at_start(data: dict[str, Any]) -> None:
        patient = data["initial_state"]["entry"][0]["resource"]
        data["panel"]["events"][0]["resources"] = [{**patient, "gender": "female"}]

    with pytest.raises(ValueError, match="Patient/fixture-a has two versions at panel minute 0"):
        PanelHistory(_edited(change_at_start))


def test_later_event_without_resources_in_a_shared_minute_is_kept(tmp_path: Path) -> None:
    def share_minute(data: dict[str, Any]) -> None:
        note, message = data["panel"]["events"][1:3]
        message["at_minutes"] = note["at_minutes"]

    task = _edited(share_minute)
    assert _reloaded(task, tmp_path) == task


def test_dataset_instants_are_utc(tmp_path: Path) -> None:
    def offset(data: dict[str, Any]) -> None:
        data["panel"]["start"] = "2030-03-31T21:00:00-03:00"

    task = _edited(offset)
    assert _reloaded(task, tmp_path) == task
    history = csp.Source(tmp_path / task.family / task.id)
    instants = [
        history.cut,
        *(line["cut"] for line in history.coverage),
        *(item["availableAt"] for item in history.items),
        *(sample["request"]["asOf"] for sample in history.samples),
    ]
    assert all(instant.endswith("Z") for instant in instants)
    assert history.items[0]["availableAt"] == "2030-04-01T00:00:00Z"
    assert history.cut == "2030-04-08T00:00:00Z"


def test_dataset_is_refused_when_gym_delivers_a_version_at_another_minute(tmp_path: Path) -> None:
    task = panel_task()
    directory = tmp_path / task.family / task.id
    write_panel_dataset(task, directory)
    design = json.loads((directory / GYM_FILE).read_text(encoding="utf-8"))
    design["panel"]["events"][1]["at_minutes"] += 1
    (directory / GYM_FILE).write_text(json.dumps(design), encoding="utf-8")
    with pytest.raises(ValueError, match="the items of dataset fixture-care-panel differ"):
        load_tasks(tmp_path)


def test_dataset_is_refused_when_an_item_carries_a_mark_the_task_does_not_give(
    tmp_path: Path,
) -> None:
    task = panel_task()
    directory = tmp_path / task.family / task.id
    write_panel_dataset(task, directory)
    path = directory / "items" / "items.jsonl"
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines[-1]["reference"] == "DocumentReference/fixture-note"
    lines[-1]["availability"] = "assumed"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    with pytest.raises(ValueError, match="the items of dataset fixture-care-panel differ"):
        load_tasks(tmp_path)


def test_dataset_is_refused_when_gym_delivers_another_version_with_an_equal_number(
    tmp_path: Path,
) -> None:
    def result(value: float) -> dict[str, Any]:
        return {
            "resourceType": "Observation",
            "id": "fixture-result",
            "status": "final",
            "code": {"text": "Potassium"},
            "subject": {"reference": "Patient/fixture-a"},
            "valueQuantity": {"value": value, "unit": "mmol/L"},
        }

    def correct(data: dict[str, Any]) -> None:
        data["initial_state"]["entry"].append({"resource": result(4)})
        data["panel"]["events"][1]["resources"] = [result(4.0)]

    task = _edited(correct)
    directory = tmp_path / task.family / task.id
    write_panel_dataset(task, directory)
    design = json.loads((directory / GYM_FILE).read_text(encoding="utf-8"))
    design["panel"]["events"][1]["resources"][0]["version"] = "1"
    (directory / GYM_FILE).write_text(json.dumps(design), encoding="utf-8")
    with pytest.raises(ValueError, match="the items of dataset fixture-care-panel differ"):
        load_tasks(tmp_path)


def test_dataset_is_refused_when_gym_delivers_a_version_it_does_not_hold(tmp_path: Path) -> None:
    task = panel_task()
    directory = tmp_path / task.family / task.id
    write_panel_dataset(task, directory)
    design = json.loads((directory / GYM_FILE).read_text(encoding="utf-8"))
    design["panel"]["events"][1]["resources"][0]["version"] = "2"
    (directory / GYM_FILE).write_text(json.dumps(design), encoding="utf-8")
    with pytest.raises(ValueError, match="DocumentReference/fixture-note/2 is not in the dataset"):
        load_tasks(tmp_path)
