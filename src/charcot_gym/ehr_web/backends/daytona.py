"""Run synthetic EHR episodes in private Daytona Linux VMs."""

from __future__ import annotations

import json
import logging
import re
import shlex
import time
from contextlib import suppress
from functools import cache
from math import ceil
from random import SystemRandom
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from charcot_gym.ehr_web.backends import BackendUnavailableError
from charcot_gym.ehr_web.backends.guest import CDP_PORT, EHR_URL, bundled_tasks, task_digest
from charcot_gym.ehr_web.browser import BrowserConfig, BrowserDriver
from charcot_gym.ehr_web.state import EhrState
from charcot_gym.runner.defaults import EPISODE_TIMEOUT
from charcot_gym.task import Task

if TYPE_CHECKING:
    from daytona import Daytona, Sandbox

TTL_MINUTES = ceil(EPISODE_TIMEOUT / 60) + 2
_TIMEOUT = 25
_COMPONENT = {"charcot-component": "ehr-web-daytona"}
_RANDOM = SystemRandom()
_TASKS = cache(bundled_tasks)
_LOG = logging.getLogger(__name__)


def _client() -> Daytona:
    try:
        from daytona import Daytona
    except ImportError as error:
        raise RuntimeError("Install the ehr-web-daytona extra to run Daytona VMs.") from error
    return Daytona()


def _prefix(run_id: str) -> str:
    if re.fullmatch(r"[a-z0-9]{1,32}", run_id) is None:
        raise ValueError("Daytona run IDs must contain 1-32 lowercase letters or digits.")
    return f"charcot-ehr-{run_id}-"


class DaytonaBackend:
    """Own a disposable Linux VM booted from a Daytona image snapshot."""

    def __init__(self, image_snapshot: str, *, run_id: str | None = None) -> None:
        self.image_snapshot = image_snapshot
        self.run_id = run_id if run_id is not None else uuid4().hex
        self._prefix = _prefix(self.run_id)
        self._sandbox: Sandbox | None = None
        self._driver: BrowserDriver | None = None
        self._config: BrowserConfig | None = None
        self._patients: list[dict[str, Any]] = []
        self._started_at: float | None = None
        self.cold_start_seconds = 0.0
        self.vm_seconds = 0.0

    def reset(self, task: Task, seed: int, config: BrowserConfig) -> BrowserDriver:
        if _TASKS().get(task.id) != task:
            raise ValueError(
                "The Daytona backend accepts only bundled synthetic EHR browser tasks."
            )
        self._config = config
        self._patients = EhrState(task, seed).patients()
        try:
            client = _client()
            from daytona import CreateSandboxFromSnapshotParams, SandboxClass

            if (
                client.snapshot.get(self.image_snapshot).sandbox_class
                != SandboxClass.LINUX_VM.value
            ):
                raise BackendUnavailableError("Daytona requires a Linux VM image snapshot.")
            params = CreateSandboxFromSnapshotParams(
                name=self._name("parent"),
                snapshot=self.image_snapshot,
                os_user="gym",
                labels=self._labels(),
                public=False,
                network_block_all=True,
                auto_stop_interval=0,
                auto_pause_interval=0,
                ttl_minutes=TTL_MINUTES,
            )
            self._started_at = time.monotonic()
            self._sandbox = client.create(params, timeout=_TIMEOUT)
            self.cold_start_seconds = time.monotonic() - self._started_at
            self._check_isolation()
            self._guest(
                ["serve", task.id, str(seed), *([] if config.headless else ["--headed"])],
                background=True,
            )
            ready = self._guest(["ready"])
            if json.loads(self._guest(["task-digest"])) != task_digest(task):
                raise BackendUnavailableError(
                    "The Daytona guest task does not match the host task."
                )
            self._driver = self._attach(ready, restore=False)
            return self._driver
        except BaseException as error:
            self.close()
            if isinstance(error, Exception) and not isinstance(error, BackendUnavailableError):
                raise BackendUnavailableError("The Daytona EHR episode could not start.") from error
            raise

    def fork(self, n: int) -> list[tuple[DaytonaBackend, BrowserDriver, int]]:
        """Clone the live VM; close all children before closing the source VM."""
        if not 1 <= n <= 20:
            raise ValueError("fork count must be between 1 and 20")
        if self._sandbox is None or self._driver is None or self._config is None:
            raise RuntimeError("Only an environment that called reset() can fork.")
        children: list[tuple[DaytonaBackend, BrowserDriver, int]] = []
        try:
            for seed in _RANDOM.sample(range(2**53), n):
                child = DaytonaBackend(self.image_snapshot, run_id=self.run_id)
                child._config = self._config
                child._patients = self._patients
                try:
                    child._started_at = time.monotonic()
                    child._sandbox = self._sandbox.fork(name=child._name("child"), timeout=_TIMEOUT)
                    child.cold_start_seconds = time.monotonic() - child._started_at
                    child._check_isolation()
                    child._sandbox.set_ttl(TTL_MINUTES, request_timeout=_TIMEOUT)
                    child._sandbox.set_labels(
                        child._sandbox.labels | child._labels(), request_timeout=_TIMEOUT
                    )
                    child._guest(["reseed", str(seed)])
                    child._driver = child._attach(child._guest(["ready"]), restore=True)
                except BaseException:
                    child.close()
                    raise
                children.append((child, child._driver, seed))
        except BaseException as error:
            for child, _, _ in children:
                child.close()
            if isinstance(error, Exception):
                raise BackendUnavailableError("The Daytona EHR episode could not fork.") from error
            raise
        return children

    def snapshot(self) -> dict[str, Any]:
        try:
            raw = json.loads(self._guest(["state"]))
            if not isinstance(raw, dict) or raw.get("resourceType") != "Bundle":
                raise ValueError("The guest did not return a FHIR Bundle.")
            return raw
        except Exception as error:
            raise BackendUnavailableError("The Daytona EHR chart could not be read.") from error

    def patients(self) -> list[dict[str, Any]]:
        return self._patients

    def check_alive(self) -> None:
        try:
            if self._driver is None or not self._driver.is_connected():
                raise RuntimeError("Chromium disconnected.")
            self._guest(["health"])
        except Exception as error:
            raise BackendUnavailableError("The Daytona EHR episode was interrupted.") from error

    def close(self) -> None:
        if self._driver is not None:
            with suppress(Exception):
                self._driver.close()
            self._driver = None
        if self._sandbox is not None:
            try:
                self._sandbox.delete(timeout=_TIMEOUT, wait=True)
            except Exception:
                _LOG.warning(
                    "Daytona VM deletion failed; TTL and sweep remain: %s", self._sandbox.id
                )
            finally:
                assert self._started_at is not None
                self.vm_seconds = time.monotonic() - self._started_at
                self._sandbox = None
        self._started_at = None

    def _name(self, role: str) -> str:
        return f"{self._prefix}{role}-{uuid4().hex[:12]}"

    def _labels(self) -> dict[str, str]:
        return _COMPONENT | {"charcot-run": self.run_id}

    def _check_isolation(self) -> None:
        from daytona import SandboxClass

        assert self._sandbox is not None
        if (
            self._sandbox.sandbox_class != SandboxClass.LINUX_VM.value
            or self._sandbox.public is not False
            or self._sandbox.network_block_all is not True
        ):
            raise BackendUnavailableError("Daytona did not provide a private, isolated Linux VM.")

    def _guest(self, args: list[str], *, background: bool = False) -> str:
        assert self._sandbox is not None
        command = f"python -m charcot_gym.ehr_web.backends.guest {shlex.join(args)}"
        if background:
            command = f"nohup {command} </dev/null >/tmp/charcot-ehr-guest.log 2>&1 &"
        reply = self._sandbox.process.exec(
            command,
            cwd="/home/gym",
            env={"PLAYWRIGHT_BROWSERS_PATH": "/ms-playwright"},
            timeout=_TIMEOUT,
        )
        if reply.exit_code != 0:
            raise RuntimeError(f"Daytona guest command failed: {args[0]}")
        result = reply.result
        if not isinstance(result, str):
            raise RuntimeError(f"Daytona guest did not return text: {args[0]}")
        return result

    def _attach(self, ready: str, *, restore: bool) -> BrowserDriver:
        assert self._sandbox is not None and self._config is not None
        path = urlsplit(ready.strip()).path
        preview = self._sandbox.get_preview_link(CDP_PORT, request_timeout=_TIMEOUT)
        url = urlsplit(preview.url)
        if not preview.token or url.scheme != "https" or not path.startswith("/devtools/browser/"):
            raise RuntimeError("Daytona did not provide private CDP access.")
        return BrowserDriver(
            EHR_URL,
            self._config,
            cdp_url=urlunsplit(("wss", url.netloc, url.path.rstrip("/") + path, "", "")),
            cdp_headers={"x-daytona-preview-token": preview.token},
            restore=restore,
        )

    @classmethod
    def sweep_orphans(cls, run_id: str) -> tuple[list[str], list[str]]:
        """Delete only this completed run's VMs and return removed and remaining IDs."""
        prefix = _prefix(run_id)
        client = _client()
        child_name = re.compile(rf"{prefix}child-[0-9a-f]{{12}}")

        def owned() -> list[Sandbox]:
            # A timed-out fork may exist before the SDK returns it for labeling.
            return [
                vm
                for vm in client.list(request_timeout=_TIMEOUT)
                if vm.name.startswith(prefix)
                and (
                    child_name.fullmatch(vm.name)
                    or all(vm.labels.get(key) == val for key, val in _COMPONENT.items())
                )
            ]

        removed = []
        for vm in sorted(owned(), key=lambda item: item.name):
            try:
                vm.delete(timeout=_TIMEOUT, wait=True)
                removed.append(vm.id)
            except Exception:
                _LOG.warning("Daytona sweep could not delete VM: %s", vm.id)
        return removed, [vm.id for vm in owned()]
