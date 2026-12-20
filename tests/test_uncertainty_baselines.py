import json
from pathlib import Path

import pytest

from charcot_gym.cli import main
from charcot_gym.env import ClinicalEnv, ToolCall
from charcot_gym.runner import uncertainty_baselines
from charcot_gym.runner.uncertainty_baselines import run_baseline_episode
from charcot_gym.surfaces.epicl_posterior import POSTERIOR_TOOL
from charcot_gym.task import Task, load_tasks
from charcot_gym.tools import with_epicl_posterior


@pytest.fixture(scope="module")
def uncertainty_tasks() -> list[Task]:
    return [
        task
        for task in load_tasks()
        if task.family in {"clinical_uncertainty", "pharma_uncertainty"}
    ]


@pytest.mark.parametrize(
    "scenario",
    [
        "next_a1c-persistent-drift",
        "egfr-worsening-heldout-acute-shock",
        "new-condition-persistent-drift",
        "null-effect",
        "dependent-sources",
    ],
)
def test_bayesian_baseline_submits_valid_forecasts(
    uncertainty_tasks: list[Task], scenario: str
) -> None:
    task = next(task for task in uncertainty_tasks if task.metadata["scenario_id"] == scenario)
    result = run_baseline_episode(task, "bayesian")
    assert result.score is not None
    assert all(check.passed for check in result.score.checks)
    assert result.trajectory[-1]["action"]["type"] == "submit"
    assert run_baseline_episode(task, "bayesian").trajectory == result.trajectory


def test_baseline_eval_is_a_replayable_leaderboard_submission(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "bayesian"
    leaderboard = tmp_path / "board"
    assert (
        main(["eval", "--baseline", "bayesian", "--tasks-per-family", "1", "--out", str(run)]) == 0
    )
    assert (
        main(
            [
                "leaderboard",
                str(run),
                "--split",
                "public",
                "--updated",
                "2026-12-06",
                "--out",
                str(leaderboard),
            ]
        )
        == 0
    )
    data = json.loads((leaderboard / "leaderboard.json").read_text())
    assert data["models"][0]["model"] == "baseline/bayesian"
    assert set(data["models"][0]["families"]) == {"clinical_uncertainty", "pharma_uncertainty"}
    episode = json.loads((run / "episodes.jsonl").read_text().splitlines()[0])
    capsys.readouterr()
    assert main(["replay", episode["task_id"], str(run / episode["trajectory_path"])]) == 0
    assert json.loads(capsys.readouterr().out)["value"] == episode["score"]


def test_baseline_eval_does_not_score_an_expired_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = iter((0.0, 0.0, 2.0, 2.0))
    monkeypatch.setattr(uncertainty_baselines, "monotonic", lambda: next(clock))
    assert (
        main(
            [
                "eval",
                "--baseline",
                "bayesian",
                "--family",
                "clinical_uncertainty",
                "--tasks-per-family",
                "1",
                "--episode-timeout-s",
                "1",
                "--out",
                str(tmp_path),
            ]
        )
        == 0
    )
    episode = json.loads((tmp_path / "episodes.jsonl").read_text())
    assert episode["error_kind"] == "episode_deadline"
    assert episode["status"] == "errored"
    assert episode["score"] is None


def test_epicl_tool_aggregates_aligned_draws(uncertainty_tasks: list[Task]) -> None:
    pytest.importorskip("epicl")
    task = uncertainty_tasks[0]
    assert POSTERIOR_TOOL not in task.tools
    enabled = with_epicl_posterior(task)
    env = ClinicalEnv([enabled])
    assert POSTERIOR_TOOL in [tool["function"]["name"] for tool in env.reset(task.id).tools]
    action = ToolCall(
        name=POSTERIOR_TOOL,
        arguments={
            "features": [[0], [1], [2]],
            "labels": [1, 2, 3],
            "query": [[2], [3]],
            "sums": [[0, 1]],
            "differences": [[0, 1]],
            "samples": 4,
        },
    )
    result = env.step(action).observation.result
    assert isinstance(result, dict)
    left, right = [row["samples"] for row in result["rows"]]
    assert len(left) == len(right) == 4
    for key, operation in (("sums", lambda a, b: a + b), ("differences", lambda a, b: a - b)):
        aggregate = result[key][0]
        assert aggregate["samples"] == [operation(a, b) for a, b in zip(left, right, strict=True)]
        assert aggregate["lower"] <= aggregate["upper"]
