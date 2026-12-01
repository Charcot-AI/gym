"""Run EHR episodes in isolated E2B microVMs."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import time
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
_TEMPLATE_PATTERN = re.compile(r"[^:\s]+:sha256-[0-9a-f]{64}")
_GUEST_COMMAND = "python -m charcot_gym.ehr_web.backends.guest"
_STARTUP_MARGIN_SECONDS = 120
_TTL_SECONDS = ceil(EPISODE_TIMEOUT) + _STARTUP_MARGIN_SECONDS
_REQUEST_TIMEOUT = 25
_RATE_PER_HOUR = 0.166
_RANDOM = SystemRandom()
_BUNDLED_TASKS = cache(bundled_tasks)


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

    def __init__(self, template: str | None = None, *, run_id: str | None = None) -> None:
        self.template = template
        self.run_id = run_id
        self._sandbox: Sandbox | None = None
        self._checkpoint: str | None = None
        self._fork_point: str | None = None
        self._driver: BrowserDriver | None = None
        self._config: BrowserConfig | None = None
        self._patients: list[dict[str, Any]] = []
        self._started_at: float | None = None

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
            self._attach(restore=False).close()
            if json.loads(self._guest(["task-digest"])) != task_digest(task):
                raise BackendUnavailableError("The E2B guest task does not match the host task.")
            assert self._sandbox is not None
            expires = ceil(
                self._sandbox.get_info(request_timeout=_REQUEST_TIMEOUT).end_at.timestamp()
            )
            name = f"{_SNAPSHOT_PREFIX}-{expires}-{uuid4().hex[:12]}"
            self._checkpoint = self._sandbox.create_snapshot(
                name=name, request_timeout=_REQUEST_TIMEOUT
            ).snapshot_id
            self._fork_point = self._checkpoint
            self._driver = self._attach(restore=True)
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
        children: list[tuple[VMBackend, BrowserDriver, int]] = []
        seeds = _RANDOM.sample(range(2**53), n)
        try:
            for seed in seeds:
                child = VMBackend(self.template, run_id=self.run_id)
                child._config = self._config
                child._patients = self._patients
                try:
                    child._create(self._fork_point)
                    child._guest(["reseed", str(seed)])
                    child._driver = child._attach(restore=True)
                except BaseException:
                    child._cleanup("fork-failed")
                    raise
                children.append((child, child._driver, seed))
        except BaseException as error:
            for child, _, _ in children:
                child._cleanup("fork-failed")
            if isinstance(error, Exception):
                raise BackendUnavailableError("The E2B EHR episode could not fork.") from error
            raise
        return children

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
            timeout=_TTL_SECONDS,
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
        _LOG.info(
            "EHR VM started: sandbox=%s cold_start_seconds=%.3f",
            self._sandbox.sandbox_id,
            time.monotonic() - self._started_at,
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

    def _attach(self, *, restore: bool) -> BrowserDriver:
        assert self._sandbox is not None and self._config is not None
        path = urlsplit(self._guest(["ready"]).strip()).path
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
                elapsed = time.monotonic() - self._started_at
                _LOG.info(
                    "EHR VM teardown: sandbox=%s reason=%s elapsed_seconds=%.3f estimated_usd=%.5f",
                    sandbox_id,
                    reason,
                    elapsed,
                    elapsed * _RATE_PER_HOUR / 3600,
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
    def sweep_orphans(cls, *, now: datetime | None = None) -> tuple[list[str], list[str]]:
        """Delete expired tagged sandboxes and reset checkpoints."""
        sdk = _sandbox_class()
        now = now or datetime.now(UTC)
        vms = sdk.list(query=_sweep_query(), request_timeout=_REQUEST_TIMEOUT)
        killed = []
        while vms.has_next:
            for info in vms.next_items():
                if (
                    all(info.metadata.get(key) == value for key, value in _METADATA.items())
                    and info.end_at <= now
                    and sdk.kill(info.sandbox_id, request_timeout=_REQUEST_TIMEOUT)
                ):
                    killed.append(info.sandbox_id)
        snapshots = sdk.list_snapshots(request_timeout=_REQUEST_TIMEOUT)
        deleted = []
        pattern = re.compile(rf"{_SNAPSHOT_PREFIX}-(\d+)-[0-9a-f]{{12}}(?::[^/]+)?")
        while snapshots.has_next:
            for snapshot in snapshots.next_items():
                for name in snapshot.names:
                    match = pattern.fullmatch(name.rsplit("/", 1)[-1])
                    if match and int(match[1]) <= now.timestamp():
                        if sdk.delete_snapshot(
                            snapshot.snapshot_id, request_timeout=_REQUEST_TIMEOUT
                        ):
                            deleted.append(snapshot.snapshot_id)
                        break
        if killed or deleted:
            _LOG.warning("Swept orphaned EHR VMs and checkpoints: %s %s", killed, deleted)
        return killed, deleted
