import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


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
