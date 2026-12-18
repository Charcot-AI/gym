"""Follow public episodes while a model plays them."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from charcot_gym.grading import GRADERS
from charcot_gym.play.badges import trainer_cards
from charcot_gym.play.frames import Frame, Player
from charcot_gym.play.stage import place, verb
from charcot_gym.play.viewer import task_card, task_images
from charcot_gym.runner.evaluation import evaluate
from charcot_gym.runner.model import ModelConfig
from charcot_gym.task import Task

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

KEEP_ALIVE_S = 15.0


class LiveLog:
    """Numbered events of live episodes; reading it from the start replays the session."""

    def __init__(self, path: Path | None = None) -> None:
        self._events: list[dict[str, Any]] = []
        self._changed = threading.Condition()
        self._path = path
        self._file: TextIO | None = None

    def append(self, event: dict[str, Any]) -> None:
        """Number an event and wake every reader waiting for it."""
        with self._changed:
            numbered = {"seq": len(self._events) + 1, **event}
            self._events.append(numbered)
            # A session that fails before its first event leaves no file behind.
            if self._file is None and self._path is not None:
                self._file = self._path.open("w", encoding="utf-8")
                self._path = None
            if self._file is not None:
                self._file.write(json.dumps(numbered, ensure_ascii=False) + "\n")
                self._file.flush()
            self._changed.notify_all()

    def close(self) -> None:
        """Mark the session as finished so readers stop waiting."""
        self.append({"type": "closed"})
        if self._file is not None:
            self._file.close()
            self._file = None

    def after(self, seq: int, timeout: float | None = None) -> list[dict[str, Any]]:
        """Return the events numbered above `seq`, waiting for the first one to arrive."""
        with self._changed:
            self._changed.wait_for(lambda: len(self._events) > seq, timeout)
            return self._events[seq:]


def recorder(
    log: LiveLog, player: Player, *, tasks_dir: Path | None = None
) -> Callable[[Task, int, str, dict[str, Any]], None]:
    """Return the `on_event` hook that writes one player's attempts into the log.

    A frame that names task pictures carries them in `images`, read from `tasks_dir` first.
    """
    opened: set[str] = set()
    lock = threading.Lock()

    def open_run(run: str, task: Task, attempt: int, result: Any) -> None:
        view = task.public_view()
        log.append(
            {
                "run": run,
                "type": "opened",
                "player": player.model_dump(mode="json"),
                "attempt": attempt,
                "task": task_card(view, GRADERS.gates(task)),
                "stations": list(dict.fromkeys(place(tool) for tool in view["tools"])),
                **_pictured(_frame(None, result, {}, done=False), tasks_dir),
            }
        )

    def record(task: Task, attempt: int, kind: str, data: dict[str, Any]) -> None:
        if task.split != "public":
            raise ValueError("only public tasks can be followed live")
        run = f"{player.name}/{task.id}#{attempt}"
        with lock:
            first = run not in opened
            opened.add(run)
        if kind == "opened":
            open_run(run, task, attempt, data["result"])
        elif first:
            # An attempt the runner refused never starts, yet the page still needs its seat.
            open_run(run, task, attempt, None)
        if kind == "step":
            frame = _frame(data["action"], data["result"], data["info"], done=data["done"])
            log.append({"run": run, "type": "step", **_pictured(frame, tasks_dir)})
        elif kind != "opened":
            log.append({"run": run, "type": kind, **data})

    return record


def play(  # noqa: PLR0913
    tasks: Sequence[Task],
    configs: Mapping[str, ModelConfig],
    out_dir: Path,
    log: LiveLog,
    *,
    attempts: int = 1,
    max_cost_usd: float | None = None,
    model: BaseChatModel | None = None,
    catalog: Sequence[Task] = (),
) -> None:
    """Let every model play the tasks at the same time, then close the log.

    Each model and task gets its own public run directory under `out_dir`, capped on its own.
    With the `catalog` of all tasks, the session ends with each model's trainer card.
    """
    folders = {name: re.sub(r"[^A-Za-z0-9._-]+", "_", name) for name in configs}
    if len(set(folders.values())) < len(folders):
        raise ValueError("two models would save their runs in the same directory")
    if any(task.split != "public" for task in tasks):
        raise ValueError("only public tasks can be followed live")
    stopped = threading.Event()

    def run(name: str) -> None:
        player = Player(kind="agent", name=name)
        on_event = recorder(log, player, tasks_dir=configs[name].tasks_dir)
        try:
            for task in tasks:
                if stopped.is_set():
                    return
                evaluate(
                    [task],
                    configs[name],
                    split="public",
                    difficulty=task.difficulty,
                    modality=task.modality,
                    attempts=attempts,
                    # Attempts started together would all be paid for before the cap sees a cost.
                    concurrency=attempts if max_cost_usd is None else 1,
                    max_cost_usd=max_cost_usd,
                    out_dir=out_dir / folders[name] / task.id,
                    model=model,
                    on_event=on_event,
                )
        except BaseException:
            # A failed model must not let the others start another task.
            stopped.set()
            raise

    try:
        with ThreadPoolExecutor(max_workers=max(len(configs), 1)) as pool:
            try:
                for future in [pool.submit(run, name) for name in configs]:
                    future.result()
            finally:
                # An interrupt must not let the models start another task.
                stopped.set()
        if catalog:
            # A card goes by the name its player was shown under, like the attempts it sums up.
            cards = [
                card.model_copy(update={"name": name})
                for name, folder in folders.items()
                for card in trainer_cards(
                    sorted(path.parent for path in (out_dir / folder).glob("*/summary.json")),
                    catalog,
                )
            ]
            log.append({"type": "trainers", "trainers": [c.model_dump(mode="json") for c in cards]})
    finally:
        log.close()


def _pictured(frame: dict[str, Any], tasks_dir: Path | None) -> dict[str, Any]:
    images = task_images(frame, tasks_dir)
    return {"frame": frame, "images": images} if images else {"frame": frame}


def _frame(
    action: dict[str, Any] | None, result: Any, info: dict[str, Any], *, done: bool
) -> dict[str, Any]:
    tool = action.get("name") if action and action["type"] == "tool" else None
    return {
        **Frame(action=action, result=result, info=info, done=done).model_dump(mode="json"),
        "place": place(tool) if tool else None,
        "verb": verb(tool) if tool else None,
    }


def serve(
    log: LiveLog, page: str, *, host: str = "127.0.0.1", port: int = 0
) -> ThreadingHTTPServer:
    """Serve the game page at `/` and the log as server-sent events at `/events`."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            # A page from another site could reach this server through a rebound hostname.
            if self.headers.get("Host") not in hosts:
                self.send_error(403)
            elif self.path == "/":
                body = page.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/events":
                self._events()
            else:
                self.send_error(404)

        def _events(self) -> None:
            last = self.headers.get("Last-Event-ID", "")
            seq = int(last) if last.isdigit() else 0
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while True:
                    events = log.after(seq, KEEP_ALIVE_S)
                    if not events:
                        self.wfile.write(b": waiting\n\n")
                    for event in events:
                        seq = event["seq"]
                        data = json.dumps(event, ensure_ascii=False)
                        self.wfile.write(f"id: {seq}\ndata: {data}\n\n".encode())
                    self.wfile.flush()
                    if events and events[-1]["type"] == "closed":
                        return
            except (BrokenPipeError, ConnectionResetError):
                return

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    names = (host, "127.0.0.1", "localhost")
    hosts = {f"{name}:{server.server_address[1]}" for name in names}
    if server.server_address[1] == 80:
        # Browsers leave the default port out of the Host header.
        hosts.update(names)
    server.daemon_threads = True
    return server
