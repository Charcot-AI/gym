"""Run EHR episodes in isolated E2B microVMs."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from datetime import UTC, datetime
from functools import cache
from math import ceil
from random import SystemRandom
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit
from uuid import uuid4

from charcot_gym.ehr_web.backends import BackendUnavailableError
from charcot_gym.ehr_web.backends.guest import CDP_PORT, EHR_URL, bundled_tasks, task_digest
from charcot_gym.ehr_web.browser import BrowserConfig, BrowserDriver
from charcot_gym.ehr_web.state import EhrState
from charcot_gym.runner.defaults import EPISODE_TIMEOUT
from charcot_gym.task import Task

if TYPE_CHECKING:
    from e2b import Sandbox, SandboxQuery

_LOG = logging.getLogger(__name__)
_METADATA = {"charcot-component": "ehr-web-vm"}
_SNAPSHOT_PREFIX = "charcot-ehr-reset"
_SNAPSHOT_PATTERN = re.compile(
    rf"{_SNAPSHOT_PREFIX}(?:-r([a-z0-9]+))?-(\d+)-[0-9a-f]{{12}}(?::[^/]+)?"
)
_TEMPLATE_PATTERN = re.compile(r"[^:\s]+:sha256-[0-9a-f]{64}")
_GUEST_COMMAND = "python -m charcot_gym.ehr_web.backends.guest"
_STARTUP_MARGIN_SECONDS = 120
_TTL_SECONDS = ceil(EPISODE_TIMEOUT) + _STARTUP_MARGIN_SECONDS
_REQUEST_TIMEOUT = 25
_RANDOM = SystemRandom()
_BUNDLED_TASKS = cache(bundled_tasks)


def e2b_price_per_vm_second(vcpus: int, memory_mib: int) -> float:
    return vcpus * 0.000014 + (memory_mib / 1024) * 0.0000045


E2B_PRICE_PER_VM_SECOND = e2b_price_per_vm_second(2, 4096)


def _sandbox_class() -> type[Sandbox]:
    try:
        from e2b import Sandbox
    except ImportError as error:
        raise RuntimeError("Install the ehr-web-vm extra to run EHR tasks in E2B.") from error
    sandbox_class: type[Sandbox] = Sandbox
    return sandbox_class


def _sweep_query() -> SandboxQuery:
    from e2b import SandboxQuery

    return SandboxQuery(metadata=_METADATA)


class VMBackend:
    """Own a disposable E2B microVM and its reset checkpoint."""

    def __init__(
        self,
        template: str | None = None,
        *,
        run_id: str | None = None,
        ttl_seconds: int = _TTL_SECONDS,
    ) -> None:
        self.template = template
        self.run_id = run_id
        self._ttl_seconds = ttl_seconds
        self._sandbox: Sandbox | None = None
        self._checkpoint: str | None = None
        self._fork_point: str | None = None
        self._driver: BrowserDriver | None = None
        self._config: BrowserConfig | None = None
        self._patients: list[dict[str, Any]] = []
        self._started_at: float | None = None
        self.cold_start_seconds = 0.0
        self.vm_seconds = 0.0
        self.failed_fork_vm_seconds = 0.0

    def reset(self, task: Task, seed: int, config: BrowserConfig) -> BrowserDriver:
        """Open the bundled synthetic task and checkpoint its initialized chart and browser."""
        if _BUNDLED_TASKS().get(task.id) != task:
            raise ValueError("The VM backend accepts only bundled synthetic EHR browser tasks.")
        template = self.template or os.environ.get("CHARCOT_EHR_VM_TEMPLATE", "")
        if _TEMPLATE_PATTERN.fullmatch(template) is None:
            raise ValueError("Set CHARCOT_EHR_VM_TEMPLATE to the digest-tagged E2B template.")
        self._config = config
        self._patients = EhrState(task, seed).patients()
        try:
            self._create(template)
            self._guest(
                ["serve", task.id, str(seed), *([] if config.headless else ["--headed"])],
                background=True,
            )
            self._attach(self._guest(["ready"]), restore=False).close()
            if json.loads(self._guest(["task-digest"])) != task_digest(task):
                raise BackendUnavailableError("The E2B guest task does not match the host task.")
            assert self._sandbox is not None
            expires = ceil(
                self._sandbox.get_info(request_timeout=_REQUEST_TIMEOUT).end_at.timestamp()
            )
            run_tag = (
                f"-r{self.run_id}"
                if self.run_id and re.fullmatch(r"[a-z0-9]+", self.run_id)
                else ""
            )
            name = f"{_SNAPSHOT_PREFIX}{run_tag}-{expires}-{uuid4().hex[:12]}"
            self._checkpoint = self._sandbox.create_snapshot(
                name=name, request_timeout=_REQUEST_TIMEOUT
            ).snapshot_id
            self._fork_point = self._checkpoint
            self._driver = self._attach(self._guest(["ready"]), restore=True)
        except BaseException as error:
            self._cleanup("reset-failed")
            if isinstance(error, BackendUnavailableError):
                raise
            if isinstance(error, Exception):
                raise BackendUnavailableError("The E2B EHR episode could not start.") from error
            raise
        return self._driver

    def fork(self, n: int) -> list[tuple[VMBackend, BrowserDriver, int]]:
        """Restore independent episodes without capturing any post-reset changes."""
        if not 1 <= n <= 20:
            raise ValueError("fork count must be between 1 and 20")
        if self._sandbox is None or self._fork_point is None or self._config is None:
            raise RuntimeError("Only an environment that called reset() can fork.")
        checkpoint = self._fork_point
        seeds = _RANDOM.sample(range(2**53), n)
        children = [
            VMBackend(self.template, run_id=self.run_id, ttl_seconds=self._ttl_seconds)
            for _ in seeds
        ]
        completed: dict[int, tuple[VMBackend, BrowserDriver, int]] = {}

        def prepare(child: VMBackend, seed: int) -> str:
            child._config = self._config
            child._patients = self._patients
            child._create(checkpoint)
            child._guest(["reseed", str(seed)])
            return child._guest(["ready"])

        try:
            with ThreadPoolExecutor(max_workers=min(n, 8)) as pool:
                pending = {}
                try:
                    for index, (child, seed) in enumerate(zip(children, seeds, strict=True)):
                        pending[pool.submit(prepare, child, seed)] = index
                    for future in as_completed(pending):
                        index = pending[future]
                        child = children[index]
                        driver = child._attach(future.result(), restore=True)
                        child._driver = driver
                        completed[index] = (child, driver, seeds[index])
                except BaseException:
                    for future in pending:
                        future.cancel()
                    raise
        except BaseException as error:
            for child in children:
                child._cleanup("fork-failed")
                self.failed_fork_vm_seconds += child.vm_seconds
            if isinstance(error, Exception):
                raise BackendUnavailableError("The E2B EHR episode could not fork.") from error
            raise
        return [completed[index] for index in range(n)]

    def snapshot(self) -> dict[str, Any]:
        """Read the live FHIR state through the authenticated guest control channel."""
        try:
            raw = json.loads(self._guest(["state"]))
            if not isinstance(raw, dict) or raw.get("resourceType") != "Bundle":
                raise ValueError("The guest did not return a FHIR Bundle.")
            return raw
        except Exception as error:
            raise BackendUnavailableError("The E2B EHR chart could not be read.") from error

    def patients(self) -> list[dict[str, Any]]:
        """Read the unchanged schedule from the bundled initial chart."""
        return self._patients

    def check_alive(self) -> None:
        """Reject scoring if Chromium or EHR is unreachable."""
        try:
            if self._driver is None or not self._driver.is_connected():
                raise RuntimeError("Chromium disconnected.")
            self._guest(["health"])
        except Exception as error:
            raise BackendUnavailableError("The E2B EHR episode was interrupted.") from error

    def close(self) -> None:
        """Disconnect the browser, destroy the sandbox, and delete its checkpoint."""
        self._cleanup("closed")

    def _create(self, reference: str) -> None:
        self._started_at = time.monotonic()
        metadata = dict(_METADATA)
        if self.run_id is not None:
            metadata["charcot-run"] = self.run_id
        self._sandbox = _sandbox_class().create(
            template=reference,
            timeout=self._ttl_seconds,
            metadata=metadata,
            allow_internet_access=False,
            network={
                "allow_public_traffic": False,
                "expose_localhost_ports": False,
                "mask_request_host": "localhost:${PORT}",
            },
            lifecycle={"on_timeout": "kill"},
            request_timeout=_REQUEST_TIMEOUT,
        )
        self.cold_start_seconds = time.monotonic() - self._started_at
        _LOG.info(
            "EHR VM started: sandbox=%s cold_start_seconds=%.3f",
            self._sandbox.sandbox_id,
            self.cold_start_seconds,
        )

    def _guest(self, args: list[str], *, background: bool = False) -> str:
        assert self._sandbox is not None
        command = f"{_GUEST_COMMAND} {shlex.join(args)}"
        envs = {"PLAYWRIGHT_BROWSERS_PATH": "/ms-playwright"}
        if background:
            self._sandbox.commands.run(
                command,
                user="gym",
                cwd="/home/gym",
                envs=envs,
                background=True,
                timeout=0,
                request_timeout=_REQUEST_TIMEOUT,
            )
            return ""
        stdout: str = self._sandbox.commands.run(
            command, user="gym", cwd="/home/gym", timeout=_REQUEST_TIMEOUT
        ).stdout
        return stdout

    def _attach(self, ready: str, *, restore: bool) -> BrowserDriver:
        assert self._sandbox is not None and self._config is not None
        path = urlsplit(ready.strip()).path
        token = self._sandbox.traffic_access_token
        if not token or not path.startswith("/devtools/browser/"):
            raise RuntimeError("The VM did not provide private CDP access.")
        return BrowserDriver(
            EHR_URL,
            self._config,
            cdp_url=f"wss://{self._sandbox.get_host(CDP_PORT)}{path}",
            cdp_headers={"e2b-traffic-access-token": token},
            restore=restore,
        )

    def _cleanup(self, reason: str) -> None:
        if self._driver is not None:
            with suppress(Exception):
                self._driver.close()
            self._driver = None
        if self._sandbox is not None:
            sandbox_id = self._sandbox.sandbox_id
            try:
                self._sandbox.kill(request_timeout=_REQUEST_TIMEOUT)
            except Exception:
                _LOG.warning("EHR VM kill failed; expiration and sweep remain: %s", sandbox_id)
            finally:
                assert self._started_at is not None
                self.vm_seconds = time.monotonic() - self._started_at
                _LOG.info(
                    "EHR VM teardown: sandbox=%s reason=%s elapsed_seconds=%.3f estimated_usd=%.5f",
                    sandbox_id,
                    reason,
                    self.vm_seconds,
                    self.vm_seconds * E2B_PRICE_PER_VM_SECOND,
                )
                self._sandbox = None
        if self._checkpoint is not None:
            try:
                _sandbox_class().delete_snapshot(self._checkpoint, request_timeout=_REQUEST_TIMEOUT)
            except Exception:
                _LOG.warning("EHR checkpoint deletion failed; sweep remains: %s", self._checkpoint)
            self._checkpoint = None
        self._fork_point = None

    @classmethod
    def sweep_orphans(
        cls, *, now: datetime | None = None, run_id: str | None = None
    ) -> tuple[list[str], list[str]]:
        """Delete expired resources or all resources belonging to a completed run."""
        sdk = _sandbox_class()
        now = now or datetime.now(UTC)
        vms = sdk.list(query=_sweep_query(), request_timeout=_REQUEST_TIMEOUT)
        killed = []
        while vms.has_next:
            for info in vms.next_items():
                if (
                    all(info.metadata.get(key) == value for key, value in _METADATA.items())
                    and (
                        info.end_at <= now
                        if run_id is None
                        else info.metadata.get("charcot-run") == run_id
                    )
                    and sdk.kill(info.sandbox_id, request_timeout=_REQUEST_TIMEOUT)
                ):
                    killed.append(info.sandbox_id)
        snapshots = sdk.list_snapshots(request_timeout=_REQUEST_TIMEOUT)
        deleted = []
        while snapshots.has_next:
            for snapshot in snapshots.next_items():
                for name in snapshot.names:
                    match = _SNAPSHOT_PATTERN.fullmatch(name.rsplit("/", 1)[-1])
                    if match and (
                        int(match[2]) <= now.timestamp() if run_id is None else match[1] == run_id
                    ):
                        if sdk.delete_snapshot(
                            snapshot.snapshot_id, request_timeout=_REQUEST_TIMEOUT
                        ):
                            deleted.append(snapshot.snapshot_id)
                        break
        if killed or deleted:
            _LOG.warning("Swept orphaned EHR VMs and checkpoints: %s %s", killed, deleted)
        return killed, deleted

    @classmethod
    def remaining_resources(cls, run_id: str) -> tuple[list[str], list[str]]:
        """List the VMs and checkpoints still owned by the given run."""
        sdk = _sandbox_class()
        vms = sdk.list(query=_sweep_query(), request_timeout=_REQUEST_TIMEOUT)
        vm_ids: list[str] = []
        while vms.has_next:
            vm_ids.extend(
                vm.sandbox_id
                for vm in vms.next_items()
                if vm.metadata.get("charcot-run") == run_id
                and all(vm.metadata.get(key) == value for key, value in _METADATA.items())
            )
        snapshots = sdk.list_snapshots(request_timeout=_REQUEST_TIMEOUT)
        snapshot_ids: list[str] = []
        while snapshots.has_next:
            snapshot_ids.extend(
                snapshot.snapshot_id
                for snapshot in snapshots.next_items()
                if any(
                    (match := _SNAPSHOT_PATTERN.fullmatch(name.rsplit("/", 1)[-1]))
                    and match[1] == run_id
                    for name in snapshot.names
                )
            )
        return vm_ids, snapshot_ids
