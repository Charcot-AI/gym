"""Measure rollout throughput with deterministic replays of packaged public tasks."""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing
import os
import platform
import socket
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass
from importlib.metadata import version
from itertools import cycle, islice
from math import ceil
from pathlib import Path
from time import monotonic, perf_counter, sleep
from typing import TYPE_CHECKING, TypeVar

import httpx

from charcot_gym import ClinicalEnv, Submit, oracle_answer, oracle_turns
from charcot_gym.task import Task, load_tasks

if TYPE_CHECKING:
    from websockets.asyncio.client import ClientConnection

MODES = ("clinical", "http", "openenv", "browser")
WEBSOCKET_WORKERS = (1, 4, 8)
T = TypeVar("T")


@dataclass(frozen=True)
class Replay:
    task: Task
    actions: Sequence


class Timings:
    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = {name: [] for name in ("reset", "step", "score")}

    def record(self, operation: str, started: float) -> None:
        elapsed_ms = (perf_counter() - started) * 1000
        self.samples.setdefault(operation, []).append(elapsed_ms)

    def call(self, operation: str, function: Callable[..., T], *args: object) -> T:
        started = perf_counter()
        result = function(*args)
        self.record(operation, started)
        return result

    def summary(self, workers: int, episodes: int, elapsed: float, score_operation: str) -> dict:
        return {
            "workers": workers,
            "episodes": workers * episodes,
            "wall_seconds": round(elapsed, 4),
            "episodes_per_min": round(workers * episodes * 60 / elapsed, 2),
            "episodes_per_min_per_worker": round(episodes * 60 / elapsed, 2),
            "score_operation": score_operation,
            "latency_ms": {name: percentiles(samples) for name, samples in self.samples.items()},
        }


def percentiles(samples: list[float]) -> dict[str, int | float | None]:
    ordered = sorted(samples)
    return {
        "n": len(ordered),
        **{
            name: round(ordered[ceil(q * len(ordered)) - 1], 4) if ordered else None
            for name, q in (("p50", 0.50), ("p95", 0.95))
        },
    }


def tool_replays(tasks: list[Task]) -> list[Replay]:
    strata: dict[tuple[str, str], Task] = {}
    for task in tasks:
        if task.modality == "text" and task.family != "smoke" and task.panel is None:
            strata.setdefault((task.family, task.difficulty), task)
    return [
        Replay(
            task,
            [call for turn in oracle_turns(task) for call in turn]
            + [Submit(answer=oracle_answer(task))],
        )
        for task in strata.values()
    ]


def browser_replays(tasks: list[Task]) -> list[Replay]:
    from charcot_gym.ehr_web.oracle import oracle_plan

    return [Replay(task, oracle_plan(task)) for task in tasks if task.modality == "browser"]


def episode_order(replays: list[Replay], episodes: int, offset: int = 0) -> Iterator[Replay]:
    return islice(cycle(replays), offset, offset + episodes)


def check_score(task: Task, score: float) -> None:
    if score != 1.0:
        raise RuntimeError(f"{task.id}: expected oracle score 1.0, got {score}")


def check_step(task: Task, done: bool, terminal: bool, error: str | None = None) -> None:
    if done != terminal or error:
        raise RuntimeError(f"{task.id}: invalid oracle step (done={done}, error={error})")


def run_local(mode: str, replays: list[Replay], episodes: int) -> dict:
    tasks = [replay.task for replay in replays]
    browser = mode == "browser"
    if browser:
        from charcot_gym.ehr_web.env import EhrWebEnv

        context = EhrWebEnv(tasks)
    else:
        context = nullcontext(ClinicalEnv(tasks))

    def replay_episode(replay: Replay, timings: Timings) -> None:
        task, actions = replay.task, replay.actions
        timings.call("reset", env.reset, task.id, task.seed)
        for action in actions[:-1]:
            result = timings.call("step", env.step, action)
            check_step(task, result.done, False, result.info.get("error"))
        terminal = timings.call("score" if browser else "submit", env.step, actions[-1])
        check_step(task, terminal.done, True, terminal.info.get("error"))
        score = timings.call("score_read" if browser else "score", env.score)
        check_score(task, score.value)

    with context as env:
        replay_episode(replays[0], Timings())
        timings = Timings()
        started = perf_counter()
        for replay in episode_order(replays, episodes):
            replay_episode(replay, timings)
        elapsed = perf_counter() - started
    score_operation = "terminal step with verifier" if browser else "ClinicalEnv.score()"
    return timings.summary(1, episodes, elapsed, score_operation)


def serve(app: str, listener: socket.socket) -> None:
    import uvicorn

    config = uvicorn.Config(app, factory=app.endswith(":create_app"), log_level="warning")
    uvicorn.Server(config).run(sockets=[listener])


@contextmanager
def loopback_server(app: str) -> Iterator[str]:
    # A pre-bound socket avoids a port selection race and a separate process isolates the server.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP) as listener:
        listener.bind(("127.0.0.1", 0))
        address = listener.getsockname()
        process = multiprocessing.get_context("spawn").Process(target=serve, args=(app, listener))
        process.start()
    try:
        deadline = monotonic() + 30
        while process.is_alive() and monotonic() < deadline:
            try:
                connection = socket.create_connection(address, timeout=0.1)
            except OSError:
                sleep(0.02)
            else:
                connection.close()
                break
        else:
            raise RuntimeError(f"Timed out starting {app} (exit code: {process.exitcode})")
        yield f"http://{address[0]}:{address[1]}"
    finally:
        process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join()
        process.close()


def wire_actions(replays: list[Replay]) -> dict[str, list[dict]]:
    return {
        replay.task.id: [
            {
                "type": "submit" if isinstance(action, Submit) else "tool",
                **action.model_dump(mode="json"),
            }
            for action in replay.actions
        ]
        for replay in replays
    }


def run_http(replays: list[Replay], episodes: int) -> dict:
    actions = wire_actions(replays)

    def post(path: str, payload: dict) -> dict:
        return client.post(path, json=payload).raise_for_status().json()

    def replay_episode(replay: Replay, timings: Timings) -> None:
        task = replay.task
        reset = timings.call("reset", post, "/reset", {"task_id": task.id, "seed": task.seed})
        session = {"session_id": reset["session_id"]}
        for action in actions[task.id]:
            terminal = action["type"] == "submit"
            result = timings.call(
                "submit" if terminal else "step", post, "/step", session | {"action": action}
            )
            check_step(task, result["done"], terminal, result["info"].get("error"))
        score = timings.call("score", post, "/score", session)
        check_score(task, score["value"])

    with (
        loopback_server("charcot_gym.server:app") as url,
        httpx.Client(base_url=url, timeout=30, trust_env=False) as client,
    ):
        replay_episode(replays[0], Timings())
        timings = Timings()
        started = perf_counter()
        for replay in episode_order(replays, episodes):
            replay_episode(replay, timings)
        elapsed = perf_counter() - started
    return timings.summary(1, episodes, elapsed, "POST /score")


@asynccontextmanager
async def openenv_socket(url: str) -> AsyncIterator[ClientConnection]:
    from websockets.asyncio.client import connect

    async with connect(f"{url.replace('http:', 'ws:', 1)}/ws", proxy=None) as client:
        yield client
        # Let OpenEnv release its session before the next concurrency level connects.
        await client.send('{"type":"close"}')
        await asyncio.wait_for(client.wait_closed(), timeout=10)


async def run_openenv(
    replays: list[Replay], episodes: int, worker_counts: Sequence[int], processes: int
) -> list[dict]:
    actions = wire_actions(replays)

    async def exchange(client: ClientConnection, kind: str, payload: dict) -> dict:
        await client.send(json.dumps({"type": kind, "data": payload}))
        response = json.loads(await asyncio.wait_for(client.recv(), timeout=30))
        if response["type"] != "observation":
            raise RuntimeError(f"OpenEnv {kind} failed: {response}")
        return response["data"]

    async def worker(client: ClientConnection, index: int, count: int, timings: Timings) -> None:
        for replay in episode_order(replays, count, offset=index):
            task = replay.task
            started = perf_counter()
            reset = await exchange(client, "reset", {"task_id": task.id, "seed": task.seed})
            timings.record("reset", started)
            check_step(task, reset["done"], False)
            for action in actions[task.id]:
                terminal = action["type"] == "submit"
                started = perf_counter()
                outcome = await exchange(client, "step", {"call": action})
                timings.record("score" if terminal else "step", started)
                result = outcome["observation"]["result"]
                error = result.get("error") if isinstance(result, dict) else None
                # Structured score input errors are valid tool results.
                check_step(
                    task, outcome["done"], terminal, error if isinstance(error, str) else None
                )
                if terminal:
                    check_score(task, outcome["reward"])

    results = []
    with ExitStack() as servers:
        urls = [
            servers.enter_context(loopback_server("charcot_gym.openenv_adapter:create_app"))
            for _ in range(min(processes, max(worker_counts)))
        ]
        for workers in worker_counts:
            async with AsyncExitStack() as stack:
                clients = [
                    await stack.enter_async_context(openenv_socket(url))
                    for url in islice(cycle(urls), workers)
                ]
                warmup = Timings()
                await asyncio.gather(
                    *(worker(client, index, 1, warmup) for index, client in enumerate(clients))
                )
                timings = Timings()
                started = perf_counter()
                await asyncio.gather(
                    *(
                        worker(client, index, episodes, timings)
                        for index, client in enumerate(clients)
                    )
                )
                elapsed = perf_counter() - started
            row = timings.summary(workers, episodes, elapsed, "WebSocket terminal step")
            results.append(row | {"server_processes": min(len(urls), workers)})
    return results


def hardware() -> dict:
    cpu_model = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                cpu_model = value.strip()
                break
    return {
        "cpu_model": cpu_model,
        "logical_cores": os.cpu_count(),
        "affinity_cores": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "ram_gib": round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30, 2)
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names
        else None,
    }


def positive(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("count must be positive")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--episodes", type=positive, default=100, help="tool episodes per worker")
    parser.add_argument("--browser-episodes", type=positive, default=27)
    parser.add_argument(
        "--openenv-workers",
        nargs="+",
        type=int,
        choices=WEBSOCKET_WORKERS,
        default=WEBSOCKET_WORKERS,
        help="concurrent WebSocket sessions per measurement",
    )
    parser.add_argument(
        "--openenv-processes",
        type=positive,
        default=1,
        help="Uvicorn processes across which to distribute WebSocket sessions",
    )
    args = parser.parse_args()
    public = sorted((task for task in load_tasks() if task.split == "public"), key=lambda t: t.id)
    versions = {"python": platform.python_version(), "charcot-gym": version("charcot-gym")}
    workloads = {}
    results = {}
    for mode in dict.fromkeys(args.modes):
        replays = browser_replays(public) if mode == "browser" else tool_replays(public)
        workload = "browser" if mode == "browser" else "text"
        if not replays:
            raise RuntimeError(f"No public {workload} tasks found")
        workloads[workload] = [
            {"id": replay.task.id, "steps": len(replay.actions)} for replay in replays
        ]
        if mode == "openenv":
            versions.update(
                {"openenv-core": version("openenv-core"), "uvicorn": version("uvicorn")}
            )
            results[mode] = asyncio.run(
                run_openenv(replays, args.episodes, args.openenv_workers, args.openenv_processes)
            )
        elif mode == "http":
            versions["uvicorn"] = version("uvicorn")
            results[mode] = [run_http(replays, args.episodes)]
        else:
            episodes = args.episodes
            if mode == "browser":
                versions.update(
                    {"playwright": version("playwright"), "uvicorn": version("uvicorn")}
                )
                episodes = args.browser_episodes
            results[mode] = [run_local(mode, replays, episodes)]
    print(
        json.dumps(
            {
                "hardware": hardware(),
                "versions": versions,
                "workloads": workloads,
                "results": results,
            },
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
