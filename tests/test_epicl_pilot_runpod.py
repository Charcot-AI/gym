from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_run_reports_provisioned_pod_and_full_lifetime_spend(monkeypatch, tmp_path, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    launcher = import_module("scripts.epicl_pilot_runpod")
    requests = []

    def api(method, path, body=None):
        requests.append((method, path, body))
        if path == "/graphql":
            return {
                "data": {
                    "myself": {"clientBalance": 100},
                    "gpuTypes": [{"id": launcher.GPU, "securePrice": 0.89}],
                }
            }
        if method == "POST":
            return {"id": "test-pod", "cost": 0.9}
        return None

    timestamps = iter((1000, 1010, 1400))
    monkeypatch.setattr(launcher, "api", api)
    monkeypatch.setattr(launcher, "time", lambda: next(timestamps))
    monkeypatch.setattr(launcher, "wait_for_watchdog", lambda *_: None)
    monkeypatch.setattr(launcher, "run_job", lambda *_: None)
    launcher.run(SimpleNamespace(out=tmp_path / "summary.json", hours=1))

    pod = requests[1][2]
    assert pod["name"].startswith("epicl-clin-pilot-")
    assert pod["env"]["PILOT_DEADLINE"] == "4600"
    assert requests[-1][:2] == ("DELETE", "/v2/pods/test-pod")
    created, terminated = capsys.readouterr().out.splitlines()
    assert "created pod=test-pod" in created
    assert "gpu='NVIDIA GeForce RTX 4090' usd_per_hour=0.90" in created
    assert "elapsed_seconds=10.00 estimated_compute_usd=0.0025" in created
    assert "terminated pod=test-pod" in terminated
    assert "elapsed_seconds=400.00 estimated_compute_usd=0.1000" in terminated


def test_runpod_launcher_rejects_a_bad_recipe_before_billing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    launcher = import_module("scripts.epicl_pilot_runpod")
    monkeypatch.setattr(launcher, "run", lambda _: pytest.fail("a pod was requested"))
    sha = "0" * 40
    for recipe in ("--adapt wide", "--device cpu", "--ou other.json", "--seed -1"):
        monkeypatch.setattr(
            "sys.argv",
            ["x", "--branch", "b", "--revision", sha, "--out", "o.json", "--recipe", recipe],
        )
        with pytest.raises(SystemExit):
            launcher.main()
    monkeypatch.setattr(
        "sys.argv",
        ["x", "--branch", "b", "--revision", sha, "--out", "o.json", "--hours", "0.01"],
    )
    with pytest.raises(SystemExit):
        launcher.main()
