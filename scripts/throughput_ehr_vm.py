"""Compare cold synthetic EHR oracle episodes on local, E2B, and Daytona."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock
from time import perf_counter
from uuid import uuid4

from throughput import WEBSOCKET_WORKERS, Timings, check_score, hardware, percentiles, positive

from charcot_gym.ehr_web.actions import Submit
from charcot_gym.ehr_web.backends.daytona import TTL_MINUTES, DaytonaBackend
from charcot_gym.ehr_web.backends.guest import bundled_tasks, task_digest
from charcot_gym.ehr_web.backends.local import LocalBackend
from charcot_gym.ehr_web.backends.vm import (
    _TEMPLATE_PATTERN,
    _TTL_SECONDS,
    VMBackend,
    e2b_price_per_vm_second,
)
from charcot_gym.ehr_web.env import EhrWebConfig, EhrWebEnv
from charcot_gym.ehr_web.oracle import run_oracle

FORK_COUNT = 8
E2B_FORK_ONLY_TTL_SECONDS = 120
STOP_AT_USD = 45
BENCHMARK_TASK_IDS = tuple(f"ehr-web-public-{number:03d}" for number in range(1, 10))


@dataclass
class Episode:
    task_id: str
    mode: str
    score: float
    vm_seconds: float = 0.0
    latency: dict[str, list[float]] = field(default_factory=dict)


@dataclass
class Run:
    name: str
    run_id: str
    daytona_snapshot: str | None
    price: float
    e2b_template: str | None = field(default=None, kw_only=True)
    e2b_ttl_seconds: int = field(default=_TTL_SECONDS, kw_only=True)
    vm_seconds: float = 0.0
    _lock: Lock = field(default_factory=Lock)

    def new_backend(self):
        if self.name == "local":
            return LocalBackend()
        if self.name == "vm":
            return VMBackend(
                self.e2b_template, run_id=self.run_id, ttl_seconds=self.e2b_ttl_seconds
            )
        return DaytonaBackend(self.daytona_snapshot, run_id=self.run_id)

    def record_usage(self, *backends):
        with self._lock:
            self.vm_seconds += sum(
                getattr(backend, "vm_seconds", 0.0)
                + getattr(backend, "failed_fork_vm_seconds", 0.0)
                for backend in backends
            )


class TimedEnv(EhrWebEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timings = Timings()

    def reset(self, task_id, seed=0):
        return self.timings.call("reset", super().reset, task_id, seed)

    def step(self, action):
        if isinstance(action, Submit):
            return super().step(action)
        return self.timings.call("step", super().step, action)

    def score(self):
        if self._score is not None:
            return super().score()
        return self.timings.call("score", super().score)


def replay(job, run):
    task, mode = job
    backend = run.new_backend()
    try:
        with TimedEnv([task], config=EhrWebConfig(action_mode=mode), backend=backend) as env:
            score = run_oracle(env, task.id, task.seed).value
            check_score(task, score)
            env.timings.samples["cold_start"] = [backend.cold_start_seconds * 1000]
    finally:
        run.record_usage(backend)
    return Episode(task.id, mode, score, getattr(backend, "vm_seconds", 0.0), env.timings.samples)


def run_load(run, jobs, workers):
    stopped = Event()
    pending = Queue()
    for job in jobs:
        pending.put(job)

    def lane():
        samples = []
        try:
            while not stopped.is_set():
                try:
                    job = pending.get_nowait()
                except Empty:
                    break
                samples.append(replay(job, run))
        except BaseException:
            stopped.set()
            raise
        return samples

    started = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(lane) for _ in range(workers)]
        try:
            samples = [sample for future in futures for sample in future.result()]
        except BaseException:
            stopped.set()
            raise
    seconds = perf_counter() - started
    vm_seconds = sum(sample.vm_seconds for sample in samples)
    return {
        "workers": workers,
        "wall_seconds": seconds,
        "episodes": len(samples),
        "episodes_per_min": len(samples) * 60 / seconds,
        "vm_seconds": vm_seconds,
        "cost_per_1000_usd": vm_seconds * run.price * 1000 / len(samples),
        "rewards": sorted((s.task_id, s.mode, s.score) for s in samples),
        "latency_ms": {
            op: percentiles([value for sample in samples for value in sample.latency[op]])
            for op in ("cold_start", "reset", "step", "score")
        },
    }


def run_forks(run, task, count):
    timings = Timings()
    vm_seconds = 0.0
    for _ in range(count):
        backend = run.new_backend()
        forks = []
        try:
            with EhrWebEnv([task], backend=backend) as env, ExitStack() as children:
                env.reset(task.id, task.seed)
                expected = backend.snapshot()
                forks = timings.call("fork", backend.fork, FORK_COUNT)
                for child, _, _ in forks:
                    children.callback(child.close)
                if len(forks) != FORK_COUNT or any(
                    child.snapshot() != expected for child, _, _ in forks
                ):
                    raise RuntimeError(f"{run.name}: forks did not restore the initial FHIR state")
        finally:
            run.record_usage(backend, *(child for child, _, _ in forks))
        vm_seconds += backend.vm_seconds + sum(child.vm_seconds for child, _, _ in forks)
    return {
        "group_size": FORK_COUNT,
        "latency_ms": percentiles(timings.samples.get("fork", [])),
        "vm_seconds": vm_seconds,
    }


def sweep(name, run_id):
    if name == "vm":
        killed, deleted = VMBackend.sweep_orphans(run_id=run_id)
        vms, snapshots = VMBackend.remaining_resources(run_id)
    elif name == "daytona":
        killed, vms = DaytonaBackend.sweep_orphans(run_id)
        deleted, snapshots = [], []
    else:
        killed, deleted, vms, snapshots = [], [], [], []
    return {
        "swept_vm_ids": killed,
        "swept_snapshot_ids": deleted,
        "orphan_vm_ids": vms,
        "orphan_snapshot_ids": snapshots,
        "orphan_count": len(vms) + len(snapshots),
    }


def daytona_price(snapshot_name: str) -> float:
    from daytona import Daytona

    snapshot = Daytona().snapshot.get(snapshot_name)
    return (snapshot.cpu * 0.0504 + snapshot.mem * 0.0162 + snapshot.disk * 0.000108) / 3600


def e2b_price(template: str, sizing: tuple[int, int] | None = None) -> float:
    from e2b import Template

    name, _, tag = template.rpartition(":")
    try:
        builds = Template.list_builds(name, tags=[tag]).next_items()
        if len(builds) != 1:
            raise RuntimeError(f"Expected one E2B build for tag {tag}, found {len(builds)}")
    except Exception as error:
        if sizing is None:
            raise RuntimeError(
                f"Could not resolve the E2B template build: {template}. "
                "Supply --vcpu and --memory to price this template explicitly."
            ) from error
        print(
            f"E2B template sizing unavailable; pricing {sizing[0]} vCPU and {sizing[1]} MiB "
            "from the command line.",
            file=sys.stderr,
        )
        return e2b_price_per_vm_second(*sizing)
    (build,) = builds
    return e2b_price_per_vm_second(build.cpu_count, build.memory_mb)


def benchmark_tasks():
    tasks = bundled_tasks()
    return [tasks[task_id] for task_id in BENCHMARK_TASK_IDS]


def reserve(ledger, run, episodes, fork_groups):
    ttl = run.e2b_ttl_seconds if run.name == "vm" else TTL_MINUTES * 60
    estimate = (episodes + fork_groups * (FORK_COUNT + 1)) * (ttl + 60) * run.price
    with ledger.open("a+", encoding="utf-8") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        file.seek(0)
        total = sum(json.loads(line)["reserved_usd"] for line in file if line.strip())
        if total + estimate >= STOP_AT_USD:
            raise RuntimeError(
                f"Budget stop: reserved ${total:.4f} plus ${estimate:.4f} "
                f"would reach ${STOP_AT_USD}"
            )
        entry = {"backend": run.name, "run_id": run.run_id, "reserved_usd": estimate}
        file.write(json.dumps(entry) + "\n")
        file.flush()
        os.fsync(file.fileno())
    print(
        f"{run.name} run {run.run_id}: reserve ${estimate:.4f} "
        f"(cumulative ${total + estimate:.4f})",
        flush=True,
    )
    return estimate


def stop_run(_signum, _frame):
    raise KeyboardInterrupt


def same_path(first: Path, second: Path) -> bool:
    if first.resolve() == second.resolve():
        return True
    try:
        return first.samefile(second)
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("local", "vm", "daytona"))
    parser.add_argument(
        "--workers", type=int, nargs="+", choices=WEBSOCKET_WORKERS, default=WEBSOCKET_WORKERS
    )
    parser.add_argument("--fork-groups", type=positive, default=3)
    parser.add_argument("--fork-only", action="store_true", help="measure only the VM fork groups")
    parser.add_argument("--vcpu", type=positive, help="E2B vCPUs if build metadata is unavailable")
    parser.add_argument(
        "--memory", type=positive, help="E2B memory in MiB if build metadata is unavailable"
    )
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--daytona-snapshot", default=os.environ.get("CHARCOT_EHR_DAYTONA_SNAPSHOT")
    )
    parser.add_argument("--sweep-run", help="only sweep this completed run ID")
    args = parser.parse_args()
    if args.ledger is not None and same_path(args.ledger, args.output):
        parser.error("--ledger and --output must refer to different files")
    name = args.backend
    signal.signal(signal.SIGTERM, stop_run)
    if args.sweep_run:
        result = sweep(name, args.sweep_run)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        return result["orphan_count"] != 0
    paid = name != "local"
    if args.fork_only and not paid:
        parser.error("--fork-only requires a VM backend")
    if paid and args.ledger is None:
        parser.error("--ledger is required for a paid backend")
    if name == "daytona" and not args.daytona_snapshot:
        parser.error("--daytona-snapshot or CHARCOT_EHR_DAYTONA_SNAPSHOT is required")
    e2b_template = os.environ.get("CHARCOT_EHR_VM_TEMPLATE", "")
    if name == "vm" and not _TEMPLATE_PATTERN.fullmatch(e2b_template):
        parser.error("Set CHARCOT_EHR_VM_TEMPLATE to the digest-tagged E2B template.")
    if (args.vcpu is None) != (args.memory is None):
        parser.error("--vcpu and --memory must be supplied together")
    sizing = (args.vcpu, args.memory) if args.vcpu is not None else None
    price = (
        daytona_price(args.daytona_snapshot)
        if name == "daytona"
        else e2b_price(e2b_template, sizing)
        if name == "vm"
        else 0.0
    )
    tasks = benchmark_tasks()
    jobs = [(task, mode) for task in tasks for mode in ("typed", "pixel")]
    run_id = uuid4().hex
    result = {
        "backend": name,
        "run_id": run_id,
        "hardware": hardware(),
        "versions": {"python": platform.python_version(), "playwright": version("playwright")},
        "tasks": {task.id: task_digest(task) for task in tasks},
        "template": e2b_template if name == "vm" else args.daytona_snapshot,
        "price_usd_per_vm_second": price if paid else None,
        "load": [],
    }
    run = Run(
        name,
        run_id,
        args.daytona_snapshot,
        price,
        e2b_template=e2b_template or None,
        e2b_ttl_seconds=E2B_FORK_ONLY_TTL_SECONDS if args.fork_only else _TTL_SECONDS,
    )
    worker_counts = () if args.fork_only else args.workers
    if paid:
        result["reserved_usd"] = reserve(
            args.ledger, run, len(jobs) * len(worker_counts), args.fork_groups
        )
    try:
        for workers in worker_counts:
            sample = run_load(run, jobs, workers)
            result["load"].append(sample)
            print(f"{workers} workers: {sample['episodes_per_min']:.2f} episodes/min", flush=True)
        if paid:
            result["fork"] = run_forks(run, tasks[0], args.fork_groups)
    except BaseException as error:
        result["error"] = type(error).__name__
        raise
    finally:
        try:
            result["sweep"] = sweep(name, run_id)
        finally:
            result["measured_vm_seconds"] = run.vm_seconds
            result["measured_cost_usd"] = run.vm_seconds * price
            args.output.write_text(json.dumps(result, indent=2) + "\n")
    return result["sweep"]["orphan_count"] != 0


if __name__ == "__main__":
    raise SystemExit(main())
