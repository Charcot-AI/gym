import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_ehr_vm_benchmark_preserves_ledger_when_output_aliases_it(
    alias, tmp_path, monkeypatch, capsys
) -> None:
    ledger = tmp_path / "budget.jsonl"
    original = '{"reserved_usd": 1}\n'
    ledger.write_text(original)
    output = ledger if alias == "same" else tmp_path / "output.json"
    if alias == "symlink":
        output.symlink_to(ledger)
    elif alias == "hardlink":
        output.hardlink_to(ledger)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.setattr(
        sys,
        "argv",
        ["throughput_ehr_vm.py", "vm", "--ledger", str(ledger), "--output", str(output)],
    )
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(ROOT / "scripts" / "throughput_ehr_vm.py"), run_name="__main__")
    assert error.value.code == 2
    assert "--ledger and --output must refer to different files" in capsys.readouterr().err
    assert ledger.read_text() == original


def test_ehr_vm_benchmark_keeps_original_workload(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    script = runpy.run_path(str(ROOT / "scripts" / "throughput_ehr_vm.py"))
    tasks = script["benchmark_tasks"]()
    assert [task.id for task in tasks] == [f"ehr-web-public-00{i}" for i in range(1, 10)]


@pytest.mark.parametrize("state", ["active", "error"])
def test_daytona_snapshot_registration_requires_active_state(state, monkeypatch, capsys) -> None:
    snapshot = SimpleNamespace(state=state)
    client = SimpleNamespace(snapshot=SimpleNamespace(get=lambda _: snapshot))
    monkeypatch.setitem(
        sys.modules,
        "daytona",
        SimpleNamespace(
            Daytona=lambda: client,
            DaytonaNotFoundError=LookupError,
            CreateSnapshotParams=object,
            Resources=object,
            SandboxClass=object,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "daytona_api_client",
        SimpleNamespace(SnapshotState=SimpleNamespace(ACTIVE="active")),
    )
    image = "ghcr.io/example/ehr@sha256:" + "a" * 64
    monkeypatch.setattr(sys, "argv", ["build_ehr_web_daytona.py", "--image", image])
    script = ROOT / "scripts" / "build_ehr_web_daytona.py"
    if state == "active":
        runpy.run_path(str(script), run_name="__main__")
        assert capsys.readouterr().out.startswith("CHARCOT_EHR_DAYTONA_SNAPSHOT=")
    else:
        with pytest.raises(SystemExit) as error:
            runpy.run_path(str(script), run_name="__main__")
        assert error.value.code == 1
        output = capsys.readouterr()
        assert not output.out
        assert "is not active" in output.err


def test_ehr_vm_benchmark_reserves_budget_before_provisioning(tmp_path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    script = runpy.run_path(str(ROOT / "scripts" / "throughput_ehr_vm.py"))
    ledger = tmp_path / "budget.jsonl"
    reserve = script["reserve"]
    run = script["Run"]("vm", "first", None, script["e2b_price_per_vm_second"](2, 4096))
    reserved = reserve(ledger, run, 54, 3)
    assert reserved == pytest.approx(2.90628)
    entry = json.loads(ledger.read_text())
    assert entry == {"backend": "vm", "run_id": "first", "reserved_usd": reserved}
    with ledger.open("a") as file:
        print(json.dumps({"reserved_usd": 37}), file=file)
    snapshot = SimpleNamespace(cpu=4, mem=8, disk=10)
    client = SimpleNamespace(snapshot=SimpleNamespace(get={"large": snapshot}.__getitem__))
    monkeypatch.setitem(sys.modules, "daytona", SimpleNamespace(Daytona=lambda: client))
    price = script["daytona_price"]("large")
    assert price * 3600 == pytest.approx(0.33228)
    previous = ledger.read_text()
    run = script["Run"]("daytona", "second", "large", price)
    with pytest.raises(RuntimeError, match="Budget stop"):
        reserve(ledger, run, 54, 3)
    assert ledger.read_text() == previous


def test_ehr_vm_benchmark_prices_the_selected_e2b_build(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    script = runpy.run_path(str(ROOT / "scripts" / "throughput_ehr_vm.py"))
    tag = "sha256-" + "a" * 64
    template = f"ehr:{tag}"
    build = SimpleNamespace(cpu_count=4, memory_mb=6144)

    def list_builds(name, *, tags):
        assert name == "ehr"
        if tags == ["public-tag"]:
            raise PermissionError("builds are not visible to this project")
        return SimpleNamespace(next_items=lambda: [build] if tags == [tag] else [])

    monkeypatch.setitem(
        sys.modules, "e2b", SimpleNamespace(Template=SimpleNamespace(list_builds=list_builds))
    )
    price = script["e2b_price"](template, (2, 4096))
    run = script["Run"]("vm", "large", None, price, e2b_template=template)
    assert run.new_backend().template == template
    assert script["reserve"](tmp_path / "budget.jsonl", run, 54, 3) == pytest.approx(5.24394)
    with pytest.raises(RuntimeError, match="Could not resolve the E2B template build"):
        script["e2b_price"]("ehr:missing-tag")
    assert script["e2b_price"]("ehr:public-tag", (8, 8192)) == pytest.approx(0.000148)
    assert "pricing 8 vCPU and 8192 MiB" in capsys.readouterr().err


def test_ehr_vm_benchmark_measures_cleaned_up_failed_fork_children(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    script = runpy.run_path(str(ROOT / "scripts" / "throughput_ehr_vm.py"))
    run = script["Run"]("vm", "failed-fork", None, 0.000046)
    run.record_usage(SimpleNamespace(vm_seconds=5.0, failed_fork_vm_seconds=12.0))
    assert run.vm_seconds == 17.0


def test_ehr_vm_fork_only_uses_short_reservation(tmp_path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    script = runpy.run_path(str(ROOT / "scripts" / "throughput_ehr_vm.py"))
    main = script["main"]
    ledger = tmp_path / "ledger.jsonl"
    report = tmp_path / "report.json"

    def run_forks(run, _task, count):
        assert run.new_backend()._ttl_seconds == 120
        assert count == 3
        return {}

    monkeypatch.setitem(main.__globals__, "run_forks", run_forks)
    monkeypatch.setitem(main.__globals__, "e2b_price", lambda *_: 0.000046)
    monkeypatch.setitem(main.__globals__, "sweep", lambda *_: {"orphan_count": 0})
    monkeypatch.setitem(
        main.__globals__, "signal", SimpleNamespace(SIGTERM=15, signal=lambda *_: None)
    )
    monkeypatch.setenv("CHARCOT_EHR_VM_TEMPLATE", "ehr:sha256-" + "a" * 64)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "throughput_ehr_vm.py",
            "vm",
            "--fork-only",
            "--ledger",
            str(ledger),
            "--output",
            str(report),
        ],
    )
    assert main() is False
    assert json.loads(ledger.read_text())["reserved_usd"] == pytest.approx(0.22356)
    assert json.loads(report.read_text())["load"] == []


@pytest.mark.parametrize("workers", [4, 8])
def test_ehr_vm_benchmark_workers_share_pending_episodes(workers, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    script = runpy.run_path(str(ROOT / "scripts" / "throughput_ehr_vm.py"))
    run_load = script["run_load"]
    jobs = [(str(i // 2), ("typed", "pixel")[i % 2]) for i in range(2 * workers)]
    first_started = Event()
    next_ready = Event()

    def replay(job, _run):
        if job == jobs[0]:
            first_started.set()
            assert next_ready.wait(timeout=5)
        elif job == jobs[workers]:
            assert first_started.wait(timeout=5)
            next_ready.set()
        return script["Episode"](
            *job, 1.0, latency={key: [1.0] for key in ("cold_start", "reset", "step", "score")}
        )

    monkeypatch.setitem(run_load.__globals__, "replay", replay)
    result = run_load(script["Run"]("local", "test", None, 0.0), jobs, workers)
    assert result["rewards"] == sorted((*job, 1.0) for job in jobs)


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
