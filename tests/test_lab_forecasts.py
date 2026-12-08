import json
import os
import socket
from dataclasses import replace
from math import isnan
from pathlib import Path

import pytest

from charcot_gym.cli import main
from charcot_gym.runner import uncertainty_baselines
from charcot_gym.runner.chronos import Chronos
from charcot_gym.runner.uncertainty_baselines import evaluate_lab_baseline, predict_labs
from charcot_gym.tasks.lab_forecasts import LABS, LabHistory, synthetic_labs


def test_chronos_cli_contract_and_gold_isolation(tmp_path, monkeypatch):
    case = next(case for case in synthetic_labs(1) if len(case.history.readings) == 3)
    case = replace(case, history=LabHistory("hba1c", ((-42, 6.0), (-21, 7.0), (0, 8.0))))
    gold = [case]
    inputs = []

    class Forecast:
        revision = "test-checkpoint"

        def __init__(self, _path, _size):
            pass

        def quantiles(self, grids):
            inputs.append(grids)
            return [[[float(week)] * 100 for week in range(1, 14)] for _ in grids]

    def cases(seeds, *, calibration=False):
        return synthetic_labs(seeds, calibration=True) if calibration else gold

    monkeypatch.setattr(uncertainty_baselines, "synthetic_labs", cases)
    monkeypatch.setattr(uncertainty_baselines, "Chronos", Forecast)
    args = [
        "run",
        "--baseline",
        "chronos3",
        "--chronos-weights",
        str(tmp_path),
        "--out",
        str(tmp_path),
    ]
    gold[:] = [replace(case, realized=3.0, follow_up_day=1)]
    assert main(args) == 0
    first = json.loads((tmp_path / "lab_forecasts.json").read_text())["cells"][0]
    gold[:] = [replace(case, realized=3.0, follow_up_day=90)]
    assert main(args) == 0
    second = json.loads((tmp_path / "lab_forecasts.json").read_text())["cells"][0]
    assert first == second
    assert first["coverage_90"] == 1
    assert first["wis"] == first["width"] == 0
    gold[:] = [replace(case, realized=4.0, follow_up_day=90)]
    assert main(args) == 0
    changed = json.loads((tmp_path / "lab_forecasts.json").read_text())["cells"][0]
    assert changed["coverage_90"] == changed["width"] == 0
    assert changed["wis"] == 1.0
    assert len(inputs) == 3
    for (grid,) in inputs:
        assert grid[::3] == [6.0, 7.0, 8.0]
        assert all(isnan(grid[i]) for i in (1, 2, 4, 5))


def test_lab_panel_has_all_endpoints_and_short_histories_fall_back():
    cases = synthetic_labs(2)
    assert {case.history.endpoint for case in cases} == set(LABS)
    assert {len(case.history.readings) for case in cases} == {1, 2, 3, 6, 12}
    histories = [case.history for case in cases if len(case.history.readings) < 3]
    assert predict_labs(histories, "chronos3") == predict_labs(histories, "lvcf")
    single = [history for history in histories if len(history.readings) == 1]
    assert predict_labs(single, "epicl") == predict_labs(single, "lvcf")


def test_wrong_checkpoint_hash_is_rejected(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="Wrong SHA-256"):
        Chronos(tmp_path, "small")


def test_offline_chronos_smoke(monkeypatch):
    path = os.environ.get("GYM_CHRONOS_SMOKE_WEIGHTS")
    if not path:
        pytest.skip("set GYM_CHRONOS_SMOKE_WEIGHTS to a pinned Small checkpoint")

    def refuse_network(*_args, **_kwargs):
        pytest.fail("offline smoke test attempted external networking")

    monkeypatch.setattr(socket.socket, "connect", refuse_network)
    monkeypatch.setattr(socket, "getaddrinfo", refuse_network)
    result = evaluate_lab_baseline("chronos3", seeds=1, weights=Path(path))
    assert result["model_series"] == 15
    assert result["fallback_rate"] == pytest.approx(0.4)
    assert all(cell["wis"] >= 0 and cell["width"] >= 0 for cell in result["cells"])
