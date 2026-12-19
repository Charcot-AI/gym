import json
import sys
from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def controls(monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("scripts.epicl_controls")


def test_epicl_forecast_uses_aligned_joint_draws(controls, monkeypatch):
    epicl = pytest.importorskip("epicl")
    np = pytest.importorskip("numpy")
    world = controls.cohort_world(0, paired=True)
    calls = []
    expected = np.arange(controls.PREDICTIVE_DRAWS * len(world.query)).reshape(
        controls.PREDICTIVE_DRAWS, len(world.query)
    )

    def fit(self, features, labels):
        assert self.device == "cpu"
        assert self.n_estimators == 4
        assert self.size == "small"
        assert features.shape == (6, 2)
        assert labels.shape == (6,)
        return self

    def sample_joint(self, query, *, n_samples, random_state):
        assert query.shape == (9, 2)
        assert n_samples == len(expected)
        assert random_state == 0
        calls.append(query)
        return expected

    monkeypatch.setattr(epicl.EpICLRegressor, "fit", fit)
    monkeypatch.setattr(epicl.EpICLRegressor, "sample_joint", sample_joint)
    joint = controls.forecast(world, 6, "small", 4)
    assert len(calls) == 1
    draws = {track: samples for track, samples, _ in controls.distributions(joint, world)}
    np.testing.assert_array_equal(draws["row"], expected[:, 0])
    np.testing.assert_array_equal(draws["total"], expected.sum(axis=1))


def test_bayesian_sweep_and_render_without_epicl(controls, monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "epicl", None)
    controls.main(["sweep", "--bayes-only", "--worlds", "2", "--out", str(tmp_path)])
    summary = tmp_path / "summary.json"
    metrics = json.loads(summary.read_text(encoding="utf-8"))["metrics"]
    for context in controls.CONTEXTS:
        for track in ("row", "total"):
            result = metrics[f"bayes-1|{context}|all|{track}"]
            assert result["worlds"] == 10
            assert result["coverage"] == result["matched"]
            assert 0 <= result["cal_coverage"][0] <= 1
            assert result["crps"][0] >= 0
    tables = (tmp_path / "tables.md").read_text(encoding="utf-8")
    assert "### Joint sum" in tables
    controls.main(["render", str(summary)])
    assert capsys.readouterr().out == tables


def test_recalibration_preserves_nonnegative_cohort_support(controls):
    np = pytest.importorskip("numpy")
    draws = np.array([0.0, 4.0, 8.0])
    cohort = controls.recalibrate(draws, 2, nonnegative=True)
    clinical = controls.recalibrate(draws, 2, nonnegative=False)
    np.testing.assert_array_equal(cohort, [0, 4, 12])
    np.testing.assert_array_equal(clinical, [-4, 4, 12])
    assert controls.metrics(cohort, draws)["width"] == 12


def test_two_group_epicl_subset_exports_timing_without_unavailable_se(
    controls, monkeypatch, tmp_path
):
    monkeypatch.setattr(controls, "find_spec", lambda _: object())
    monkeypatch.setattr(controls, "CONFIGURATIONS", (("bayes", 1), ("small", 1), ("large", 16)))
    monkeypatch.setattr(controls, "forecast", lambda world, n, *_: controls.bayes(world, n))
    controls.main(["sweep", "--worlds", "3", "--large-16-worlds", "2", "--out", str(tmp_path)])
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    metrics = summary["metrics"]
    elapsed, stderr = metrics["large-16|3|hba1c|row"]["time"]
    assert elapsed >= 0
    assert stderr is None
    assert metrics["small-1|3|hba1c|row"]["time"][1] is not None
    assert "### Joint sum" in (tmp_path / "tables.md").read_text(encoding="utf-8")
