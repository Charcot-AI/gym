import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_ehr_vm_benchmark_reserves_budget_before_provisioning(tmp_path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    script = runpy.run_path(str(ROOT / "scripts" / "throughput_ehr_vm.py"))
    ledger = tmp_path / "budget.jsonl"
    reserve = script["reserve"]
    reserved = reserve(ledger, "vm", "first", 54, 3, price=script["E2B_PRICE"])
    assert reserved == pytest.approx(2.90628)
    entry = json.loads(ledger.read_text())
    assert entry == {"backend": "vm", "run_id": "first", "reserved_usd": reserved}
    with ledger.open("a") as file:
        print(json.dumps({"reserved_usd": 35}), file=file)
    snapshot = SimpleNamespace(cpu=4, mem=8, disk=10)
    client = SimpleNamespace(snapshot=SimpleNamespace(get={"large": snapshot}.__getitem__))
    monkeypatch.setitem(sys.modules, "daytona", SimpleNamespace(Daytona=lambda: client))
    price = script["daytona_price"]("large")
    assert price * 3600 == pytest.approx(0.33228)
    previous = ledger.read_text()
    with pytest.raises(RuntimeError, match="Budget stop"):
        reserve(ledger, "daytona", "second", 54, 3, price=price)
    assert ledger.read_text() == previous


@pytest.mark.parametrize(
    ("mode", "workers"),
    [("clinical", [1]), ("http", [1]), ("openenv", [1, 4, 8]), ("browser", [1])],
)
def test_throughput_cli_replays_one_episode_per_worker(mode: str, workers: list[int]) -> None:
    if mode == "openenv":
        pytest.importorskip("openenv")
    if mode == "browser" and os.environ.get("CHARCOT_REQUIRE_BROWSER") != "1":
        pytest.skip("Enable CHARCOT_REQUIRE_BROWSER to run the browser benchmark smoke test")
    result = subprocess.run(
        [
            sys.executable,
            "scripts/throughput.py",
            "--modes",
            mode,
            "--episodes",
            "1",
            "--browser-episodes",
            "1",
            "--openenv-processes",
            "2",
        ],
        cwd=ROOT,
        env={**os.environ, "CHARCOT_OPENENV_MAX_SESSIONS": "8"},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert {"cpu_model", "logical_cores", "ram_gib"} <= report["hardware"].keys()
    rows = report["results"][mode]
    assert [row["workers"] for row in rows] == workers
    if mode == "openenv":
        assert [row["server_processes"] for row in rows] == [1, 2, 2]
    for row in rows:
        assert row["episodes"] == row["workers"]
        assert {"reset", "step", "score"} <= row["latency_ms"].keys()
        assert row["latency_ms"]["reset"]["n"] == row["episodes"]
        assert row["latency_ms"]["score"]["n"] == row["episodes"]
        assert row["latency_ms"]["step"]["n"] > 0
