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
from charcot_gym.runner.timestral import Timestral
from charcot_gym.runner.uncertainty_baselines import evaluate_lab_baseline, predict_labs
from charcot_gym.tasks.lab_forecasts import LABS, LabHistory, synthetic_labs


@pytest.mark.parametrize(
    ("baseline", "model", "option"),
    [
        ("chronos3", "Chronos", "chronos"),
        ("timestral", "Timestral", "timestral"),
    ],
)
def test_foundation_lab_cli_contract_and_gold_isolation(
    tmp_path, monkeypatch, baseline, model, option
):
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
    monkeypatch.setattr(uncertainty_baselines, model, Forecast)
    args = [
        "run",
        "--baseline",
        baseline,
        f"--{option}-weights",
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


@pytest.mark.parametrize("baseline", ["chronos3", "timestral"])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_weekly_mixture_quantiles_at_exact_mass_boundaries(baseline, batch_size):
    def quantiles(grids):
        weeks = [list(range(1, 101))] + [[50.0] * 100 for _ in range(12)]
        return [weeks for _ in grids]

    histories = [
        LabHistory("glucose", tuple((day, 100.0 + day) for day in range(-7 * (n - 1), 1, 7)))
        for n in (3, 6, 12)
    ]
    # Two of five gaps select the second week, whose entire mass is at 50.
    days = (-49, -35, -21, -14, -7, 0)
    histories.append(LabHistory("glucose", tuple((day, 100.0 + day) for day in days)))

    forecasts = predict_labs(histories, baseline, quantiles=quantiles, batch_size=batch_size)
    assert [(bounds.lower, median, bounds.upper) for bounds, median in forecasts] == [
        (5, 50, 95),
        (5, 50, 95),
        (5, 50, 95),
        (9, 50, 92),
    ]


def test_lab_panel_has_all_endpoints_and_short_histories_fall_back():
    cases = synthetic_labs(2)
    assert {case.history.endpoint for case in cases} == set(LABS)
    assert {len(case.history.readings) for case in cases} == {1, 2, 3, 6, 12}
    histories = [case.history for case in cases if len(case.history.readings) < 3]
    assert predict_labs(histories, "chronos3") == predict_labs(histories, "lvcf")
    assert predict_labs(histories, "timestral") == predict_labs(histories, "lvcf")
    single = [history for history in histories if len(history.readings) == 1]
    assert predict_labs(single, "epicl") == predict_labs(single, "lvcf")


@pytest.mark.parametrize(("model", "size"), [(Chronos, "small"), (Timestral, "5m")])
def test_wrong_checkpoint_hash_is_rejected(tmp_path, model, size):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="Wrong SHA-256"):
        model(tmp_path, size)


@pytest.mark.parametrize(
    ("baseline", "checkpoint"),
    [
        ("chronos3", "GYM_CHRONOS_SMOKE_WEIGHTS"),
        ("timestral", "GYM_TIMESTRAL_SMOKE_WEIGHTS"),
    ],
)
def test_offline_checkpoint_smoke(monkeypatch, baseline, checkpoint):
    path = os.environ.get(checkpoint)
    if not path:
        pytest.skip(f"set {checkpoint} to the pinned default checkpoint")

    def refuse_network(*_args, **_kwargs):
        pytest.fail("offline smoke test attempted external networking")

    monkeypatch.setattr(socket.socket, "connect", refuse_network)
    monkeypatch.setattr(socket, "getaddrinfo", refuse_network)
    result = evaluate_lab_baseline(baseline, seeds=1, weights=Path(path))
    assert result["model_series"] == 15
    assert result["fallback_rate"] == pytest.approx(0.4)
    assert all(cell["wis"] >= 0 and cell["width"] >= 0 for cell in result["cells"])
