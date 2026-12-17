import json
import subprocess
import sys
from datetime import datetime, timedelta
from importlib import metadata
from pathlib import Path
from typing import Any

import csp
import pytest
from care_panel_fixtures import SLEEP, panel_task
from care_panel_policies import POLICIES, run_panel_policy

from charcot_gym import ClinicalEnv, Task, ToolCall, load_tasks, panel_dataset
from charcot_gym.env import StepResult
from charcot_gym.manifest import build_manifest
from charcot_gym.panel_dataset import PanelDataset, load_panel_datasets, write_panel_dataset

TASKS = {task.id: task for task in load_tasks() if task.panel is not None}
DATASETS = {dataset.task.id: dataset for dataset in load_panel_datasets()}
# The grader reads the panel references from Gym's evidence snapshot, not from the dataset.
GYM_ONLY = {"Evidence", "Citation"}


class ChartCheckingEnv(ClinicalEnv):
    """Compare the chart before each action with the history at the recorded cutoff."""

    def __init__(self, dataset: PanelDataset, directory: Path) -> None:
        super().__init__([dataset.task], panel_datasets=[dataset])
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


def _without_receipts(env: ClinicalEnv) -> list[dict[str, Any]]:
    entries = [entry.model_dump(mode="json") for entry in env.trajectory.entries]
    for entry in entries:
        entry["info"].pop("csp", None)
    return entries


def _edited(change: Any) -> Task:
    data = panel_task().model_dump(mode="json")
    change(data)
    return Task.model_validate(data)


def test_dataset_tasks_equal_json_tasks_and_keep_the_manifest() -> None:
    assert len(TASKS) == 20
    assert {task_id: dataset.task for task_id, dataset in DATASETS.items()} == TASKS
    tasks = load_tasks()
    from_datasets = [DATASETS[task.id].task if task.id in DATASETS else task for task in tasks]
    assert build_manifest(from_datasets) == build_manifest(tasks)


@pytest.mark.parametrize("policy", POLICIES)
def test_policy_runs_match_on_both_paths(policy: str) -> None:
    for task_id, task in TASKS.items():
        from_json = ClinicalEnv([task])
        from_dataset = ClinicalEnv([DATASETS[task_id].task], panel_datasets=[DATASETS[task_id]])
        assert run_panel_policy(task, policy, from_json) == run_panel_policy(
            task, policy, from_dataset
        )
        assert _without_receipts(from_dataset) == _without_receipts(from_json)
        assert not any("csp" in entry.info for entry in from_json.trajectory.entries)
        sessions = [entry.session_index for entry in from_dataset.trajectory.entries]
        recorded = [
            entry.session_index for entry in from_dataset.trajectory.entries if "csp" in entry.info
        ]
        assert recorded == sorted(set(sessions))


@pytest.mark.parametrize("task_id", TASKS)
def test_chart_equals_the_history_at_each_recorded_cutoff(task_id: str) -> None:
    env = ChartCheckingEnv(DATASETS[task_id], panel_dataset.PANEL_DATASETS / task_id)
    assert run_panel_policy(env._tasks[task_id], "diligent", env).value == 1.0
    assert len(env.cutoffs) == len(TASKS[task_id].panel.events)  # type: ignore[union-attr]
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
    env = ChartCheckingEnv(DATASETS[task_id], panel_dataset.PANEL_DATASETS / task_id)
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
    task_id = next(iter(TASKS))
    write_panel_dataset(TASKS[task_id], tmp_path / task_id)
    minutes = [0, *(event.at_minutes for event in TASKS[task_id].panel.events)]  # type: ignore[union-attr]
    loads = [
        PanelDataset(panel_dataset.PANEL_DATASETS / task_id),
        PanelDataset(panel_dataset.PANEL_DATASETS / task_id),
        PanelDataset(tmp_path / task_id),
    ]
    receipts = [[dataset.receipt(minute) for minute in minutes] for dataset in loads]
    assert receipts[0] == receipts[1] == receipts[2]
    assert len({receipt["snapshotDigest"] for receipt in receipts[0]}) > 1


def test_gym_runs_json_panels_without_the_protocol_package() -> None:
    script = """
import sys
sys.modules["csp"] = None
from charcot_gym import ClinicalEnv, load_tasks, oracle_turns
from charcot_gym.panel_dataset import load_panel_datasets
task = next(task for task in load_tasks() if task.panel is not None)
env = ClinicalEnv([task])
env.reset(task.id, seed=task.seed)
infos = [env.step(call).info for turn in oracle_turns(task) for call in turn]
assert env.score().value == 1.0 and not any("csp" in info for info in infos)
try:
    load_panel_datasets()
except RuntimeError as error:
    assert "charcot-gym[csp]" in str(error)
else:
    raise AssertionError("the dataset path must need the extra")
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize("owners", [["csp"], ["clinical-state", "csp"], None])
def test_dataset_path_refuses_another_csp_module(
    monkeypatch: pytest.MonkeyPatch, owners: list[str] | None
) -> None:
    monkeypatch.setattr(metadata, "packages_distributions", lambda: {"csp": owners})
    panel_dataset._protocol.cache_clear()
    with pytest.raises(RuntimeError, match="clinical-state"):
        load_panel_datasets()
    panel_dataset._protocol.cache_clear()


@pytest.mark.parametrize("resource_id", ["fixture-note", "fixture-other-note"])
def test_converter_refuses_a_later_event_that_delivers_in_a_shared_minute(
    tmp_path: Path, resource_id: str
) -> None:
    def share_minute(data: dict[str, Any]) -> None:
        note, message = data["panel"]["events"][1:3]
        message["at_minutes"] = note["at_minutes"]
        message["resources"] = [{**note["resources"][0], "id": resource_id}]

    with pytest.raises(ValueError, match="event caregiver delivers resources at panel minute 60"):
        write_panel_dataset(_edited(share_minute), tmp_path / "panel")


def test_converter_refuses_two_versions_of_a_resource_at_one_minute(tmp_path: Path) -> None:
    def change_at_start(data: dict[str, Any]) -> None:
        patient = data["initial_state"]["entry"][0]["resource"]
        data["panel"]["events"][0]["resources"] = [{**patient, "gender": "female"}]

    with pytest.raises(ValueError, match="Patient/fixture-a has two versions at panel minute 0"):
        write_panel_dataset(_edited(change_at_start), tmp_path / "panel")


def test_converter_keeps_a_later_event_without_resources_in_a_shared_minute(
    tmp_path: Path,
) -> None:
    def share_minute(data: dict[str, Any]) -> None:
        note, message = data["panel"]["events"][1:3]
        message["at_minutes"] = note["at_minutes"]

    task = _edited(share_minute)
    write_panel_dataset(task, tmp_path / "panel")
    assert PanelDataset(tmp_path / "panel").task == task


def test_converter_writes_utc_instants(tmp_path: Path) -> None:
    def offset(data: dict[str, Any]) -> None:
        data["panel"]["start"] = "2030-03-31T21:00:00-03:00"

    task = _edited(offset)
    write_panel_dataset(task, tmp_path / "panel")
    history = csp.Source(tmp_path / "panel")
    instants = [
        history.cut,
        *(line["cut"] for line in history.coverage),
        *(item["availableAt"] for item in history.items),
        *(sample["request"]["asOf"] for sample in history.samples),
    ]
    assert all(instant.endswith("Z") for instant in instants)
    assert history.items[0]["availableAt"] == "2030-04-01T00:00:00Z"
    assert history.cut == "2030-04-08T00:00:00Z"
    assert PanelDataset(tmp_path / "panel").task == task


def test_env_refuses_a_dataset_that_is_not_its_task() -> None:
    dataset = next(iter(DATASETS.values()))
    changed = dataset.task.model_copy(update={"prompt": "Another prompt."})
    with pytest.raises(ValueError, match="does not match"):
        ClinicalEnv([changed], panel_datasets=[dataset])
    with pytest.raises(ValueError, match="does not match"):
        ClinicalEnv([panel_task()], panel_datasets=[dataset])


def test_dataset_is_refused_when_gym_delivers_a_version_at_another_minute(tmp_path: Path) -> None:
    write_panel_dataset(panel_task(), tmp_path / "panel")
    path = tmp_path / "panel" / panel_dataset.GYM_FILE
    design = json.loads(path.read_text(encoding="utf-8"))
    design["panel"]["events"][1]["at_minutes"] += 1
    path.write_text(json.dumps(design), encoding="utf-8")
    with pytest.raises(ValueError, match="DocumentReference/fixture-note/1 is not in the dataset"):
        PanelDataset(tmp_path / "panel")
