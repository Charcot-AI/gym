import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from charcot_gym.grading.families.pharma_uncertainty import study_reference
from charcot_gym.task import load_tasks

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "paper_r1_v2.py"


@pytest.mark.parametrize("archive_prefix", ["", "./"])
def test_summary_keeps_metric_denominators_and_marks_missing_episodes(tmp_path, archive_prefix):
    archive = tmp_path / "r1-v2.tar"
    output = tmp_path / "summary.json"
    tasks = load_tasks()
    events = [
        task
        for task in tasks
        if task.family == "clinical_uncertainty" and "values" not in task.gold
    ]
    study = next(
        task for task in tasks if task.family == "pharma_uncertainty" and "ate" in task.gold
    )
    prefix = f"{archive_prefix}r1v2-runs/test_model/seed-0"
    with tarfile.open(archive, "w") as tar:

        def add(name, payload):
            data = payload.encode()
            member = tarfile.TarInfo(f"{prefix}/{name}")
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))

        add("config.json", json.dumps({"model": {"model": "test/model"}}))
        add(
            "selection.json", json.dumps({"split_versions": ["public-2"], "tasks_per_family": None})
        )
        episodes = []
        for task, answer in zip(
            [*events[:2], study],
            [{"probability": 0.5}, {}, study_reference(study)],
            strict=True,
        ):
            trajectory = {
                "task_id": task.id,
                "attempt": 1,
                "trajectory": [{"action": {"type": "submit", "answer": answer}}],
            }
            path = f"trajectories/{task.id}.json"
            add(path, json.dumps(trajectory))
            episodes.append(
                {
                    "task_id": task.id,
                    "attempt": 1,
                    "family": task.family,
                    "status": "scored",
                    "trajectory_path": path,
                }
            )
        add("episodes.jsonl", "\n".join(map(json.dumps, episodes)))

    subprocess.run([sys.executable, str(SCRIPT), str(archive), "--output", str(output)], check=True)
    summary = json.loads(output.read_text())
    [model] = summary["models"]
    clinical = model["families"]["clinical_uncertainty"]
    pharma = model["families"]["pharma_uncertainty"]
    assert model["id"] == "test/model"
    assert model["missing_seeds"] == [1, 2]
    assert model["runs"] == [
        {
            "seed": 0,
            "partial_run": True,
            "n_episodes": {"clinical_uncertainty": 2, "pharma_uncertainty": 1},
        }
    ]
    assert clinical["partial_seeds"] == [0]
    assert clinical["n_episodes"] == 2
    assert clinical["n_valid"] == 1
    assert clinical["validity"] == 0.5
    assert clinical["metrics"]["brier"] == {"mean": 0.25, "n": 1}
    assert clinical["metrics"]["log_loss"] == {"mean": pytest.approx(0.69314718), "n": 1}
    assert clinical["metrics"]["decision_regret"] == {"mean": None, "n": 0}
    assert pharma["metrics"]["coverage"] == {"mean": 1.0, "n": 1}
    assert pharma["metrics"]["wis"] == {"mean": 0.0, "n": 1}
    assert all(task.id not in output.read_text() for task in [*events[:2], study])


def test_summary_rejects_colliding_archive_members(tmp_path):
    archive = tmp_path / "duplicate.tar"
    name = "r1v2-runs/test_model/seed-0/episodes.jsonl"
    with tarfile.open(archive, "w") as tar:
        tar.addfile(tarfile.TarInfo(name))
        tar.addfile(tarfile.TarInfo(f"./{name}"))
    output = tmp_path / "summary.json"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(archive), "--output", str(output)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert f"Duplicate normalized archive path: {name}" in result.stderr
    assert not output.exists()
