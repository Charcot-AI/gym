from __future__ import annotations

import hashlib
import json
import os
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from threading import Barrier, Event, get_ident
from types import SimpleNamespace
from unittest.mock import DEFAULT, MagicMock
from uuid import uuid4

import pytest

from charcot_gym.ehr_web import env as ehr_env
from charcot_gym.ehr_web.backends import BackendUnavailableError
from charcot_gym.ehr_web.backends import local as locals_
from charcot_gym.ehr_web.backends import vm as vms
from charcot_gym.ehr_web.backends.guest import bundled_tasks, task_digest
from charcot_gym.ehr_web.backends.local import LocalBackend
from charcot_gym.ehr_web.env import EhrWebConfig, EhrWebEnv
from charcot_gym.ehr_web.oracle import oracle_plan, run_oracle
from charcot_gym.ehr_web.state import EhrState
from charcot_gym.grading import Assertion, GraderRegistry, GradingSpec, Score
from charcot_gym.grading.rules import required_audit
from charcot_gym.runner.defaults import EPISODE_TIMEOUT
from charcot_gym.task import Task

TASKS = bundled_tasks()
NOTE_TASK = next(task for task in TASKS.values() if task.metadata["scenario"] == "note_sign")
TEMPLATE = "ehr-web-vm:sha256-" + "f" * 64
requires_e2b = pytest.mark.skipif(
    not os.environ.get("E2B_API_KEY"), reason="E2B_API_KEY is not set"
)


def test_backend_selection() -> None:
    assert isinstance(EhrWebEnv([])._backend, LocalBackend)
    assert isinstance(EhrWebEnv([], backend="local")._backend, LocalBackend)
    assert isinstance(EhrWebEnv([], backend="vm")._backend, vms.VMBackend)
    with pytest.raises(ValueError, match="backend must be"):
        EhrWebEnv([], backend="invalid")


def test_backend_lifecycle_and_chart_scoring() -> None:
    driver = MagicMock()
    driver.url.return_value = "/schedule"
    backend = MagicMock()
    backend.reset.return_value = driver
    backend.snapshot.return_value = EhrState(NOTE_TASK, 7).snapshot()
    with EhrWebEnv([NOTE_TASK], config=EhrWebConfig(observation=()), backend=backend) as env:
        assert env.reset(NOTE_TASK.id, seed=7).url == "/schedule"
        result = env.step({"type": "submit"})
        assert result.done and result.reward == env.score().value
        backend.snapshot.assert_called_once_with()
        env.reset(NOTE_TASK.id, seed=8)
        assert env.state["step_count"] == 0
        assert backend.reset.call_count == 2
        assert backend.close.call_count == 2
    assert backend.close.call_count == 3


def test_backend_without_receipts_fails_required_audit(monkeypatch) -> None:
    backend = MagicMock(spec=vms.VMBackend)
    backend.reset.return_value.url.return_value = "/schedule"
    backend.snapshot.return_value = EhrState(NOTE_TASK, 7).snapshot()
    registry = GraderRegistry()
    registry.register(
        NOTE_TASK.verifier,
        lambda _: GradingSpec(
            (Assertion("audit", "%events", required_audit(lambda _: True), halt=True),),
            lambda checks, _: Score(value=1, passed=True, checks=list(checks)),
        ),
    )
    monkeypatch.setattr(ehr_env, "GRADERS", registry)
    with EhrWebEnv([NOTE_TASK], config=EhrWebConfig(observation=()), backend=backend) as env:
        env.reset(NOTE_TASK.id)
        assert env.step({"type": "submit"}).done
        assert not env.score().passed
        assert env.score().checks[0].detail == "audit unavailable"


def test_infrastructure_failure_is_unscored_and_closes() -> None:
    backend = MagicMock()
    backend.snapshot.side_effect = BackendUnavailableError("VM disconnected")
    env = EhrWebEnv([NOTE_TASK], config=EhrWebConfig(observation=()), backend=backend)
    env.reset(NOTE_TASK.id)
    with pytest.raises(BackendUnavailableError, match="VM disconnected"):
        env.step({"type": "submit"})
    with pytest.raises(BackendUnavailableError, match="VM disconnected"):
        env.score()
    assert backend.close.call_count == 2


def test_local_startup_failure_is_unscored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(locals_, "BrowserDriver", MagicMock(side_effect=OSError("no chromium")))
    env = EhrWebEnv([NOTE_TASK], config=EhrWebConfig(observation=()))
    with pytest.raises(BackendUnavailableError, match="could not start"):
        env.reset(NOTE_TASK.id)
    with pytest.raises(BackendUnavailableError):
        env.score()
    assert env._backend._server_thread is None


def _sandbox(task: Task = NOTE_TASK) -> MagicMock:
    sandbox = MagicMock()
    sandbox.commands.run.return_value.stdout = "ws://localhost/devtools/browser/test"
    sandbox.commands.run.side_effect = lambda command, **_: (
        SimpleNamespace(stdout=json.dumps(task_digest(task)))
        if command.endswith(" task-digest")
        else DEFAULT
    )
    sandbox.get_host.return_value = "example.invalid"
    sandbox.traffic_access_token = "test-only"
    sandbox.create_snapshot.return_value.snapshot_id = "reset-snapshot"
    sandbox.get_info.return_value.end_at = datetime(2026, 1, 1, 0, 12, tzinfo=UTC)
    return sandbox


@pytest.mark.parametrize("fail_attach", [False, True])
def test_vm_reset_checkpoints_and_tears_down(
    monkeypatch: pytest.MonkeyPatch, fail_attach: bool
) -> None:
    sdk = MagicMock()
    sandbox = _sandbox()
    sdk.create.return_value = sandbox
    driver = MagicMock()
    attach = MagicMock(
        side_effect=[driver, RuntimeError("connection lost") if fail_attach else driver]
    )
    monkeypatch.setattr(vms, "_sandbox_class", lambda: sdk)
    monkeypatch.setattr(vms, "BrowserDriver", attach)
    with EhrWebEnv(
        [NOTE_TASK], config=EhrWebConfig(observation=()), backend=vms.VMBackend(TEMPLATE)
    ) as env:
        if fail_attach:
            with pytest.raises(BackendUnavailableError, match="could not start"):
                env.reset(NOTE_TASK.id)
        else:
            env.reset(NOTE_TASK.id)
            assert not sandbox.kill.called
        network = sdk.create.call_args.kwargs
        assert not network["allow_internet_access"]
        assert network["network"] == {
            "allow_public_traffic": False,
            "expose_localhost_ports": False,
            "mask_request_host": "localhost:${PORT}",
        }
        assert network["lifecycle"] == {"on_timeout": "kill"}
        assert network["timeout"] > 0
        assert network["metadata"]["charcot-component"] == "ehr-web-vm"
        assert [call.kwargs["restore"] for call in attach.call_args_list] == [False, True]
        sandbox.create_snapshot.assert_called_once()
    sandbox.kill.assert_called_once()
    assert sdk.delete_snapshot.call_args.args == ("reset-snapshot",)


def test_vm_and_fork_outlast_episode_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = MagicMock()
    parent, child = _sandbox(), _sandbox()
    sdk.create.side_effect = [parent, child]
    monkeypatch.setattr(vms, "_sandbox_class", lambda: sdk)
    monkeypatch.setattr(vms, "BrowserDriver", MagicMock())
    with ExitStack() as stack:
        env = stack.enter_context(
            EhrWebEnv(
                [NOTE_TASK], config=EhrWebConfig(observation=()), backend=vms.VMBackend(TEMPLATE)
            )
        )
        env.reset(NOTE_TASK.id)
        fork = stack.enter_context(env.fork(1)[0])
        with pytest.raises(RuntimeError, match=r"called reset\(\) can fork"):
            fork.fork(1)
        root_call, fork_call = sdk.create.call_args_list
        assert root_call.kwargs["timeout"] > EPISODE_TIMEOUT
        assert fork_call.kwargs["timeout"] == root_call.kwargs["timeout"]
        snapshot_name = parent.create_snapshot.call_args.kwargs["name"]
        assert int(snapshot_name.split("-")[-2]) == parent.get_info.return_value.end_at.timestamp()


@pytest.mark.parametrize("failure", [None, "reseed", "attach"])
def test_vm_fork_prepares_children_concurrently_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, failure: str | None
) -> None:
    sdk = MagicMock()
    parent = _sandbox()
    children = [_sandbox() for _ in range(3)]
    available = iter(children)
    barrier = Barrier(len(children))
    second_attached = Event()
    caller = get_ident()
    drivers = []

    def guest(sandbox):
        def run(command, **_):
            if " reseed " in command:
                seed = command.split()[-1]
                if failure is None and seed == "1":
                    assert second_attached.wait(5)
                if failure == "reseed" and seed == "2":
                    raise RuntimeError("reseed failed")
                sandbox.traffic_access_token = seed
            return DEFAULT

        return run

    for sandbox in children:
        sandbox.commands.run.side_effect = guest(sandbox)

    def create(*, template, **_):
        if template == TEMPLATE:
            return parent
        assert template == "reset-snapshot"
        sandbox = next(available)
        barrier.wait(5)
        return sandbox

    def attach(*_, cdp_headers, **__):
        assert get_ident() == caller
        seed = cdp_headers["e2b-traffic-access-token"]
        if seed == "2":
            if failure == "attach":
                raise RuntimeError("attach failed")
            second_attached.set()
        driver = MagicMock()
        if seed != "test-only":
            drivers.append(driver)
        return driver

    sdk.create.side_effect = create
    monkeypatch.setattr(vms, "_sandbox_class", lambda: sdk)
    monkeypatch.setattr(vms, "BrowserDriver", attach)
    monkeypatch.setattr(vms._RANDOM, "sample", lambda *_: [1, 2, 3])
    with ExitStack() as stack:
        backend = vms.VMBackend(TEMPLATE, ttl_seconds=120)
        stack.callback(backend.close)
        backend.reset(NOTE_TASK, 0, vms.BrowserConfig())
        if failure:
            with pytest.raises(BackendUnavailableError, match="could not fork") as error:
                backend.fork(3)
            assert str(error.value.__cause__) == f"{failure} failed"
            assert backend.failed_fork_vm_seconds > 0
            for driver in drivers:
                driver.close.assert_called_once()
        else:
            forks = backend.fork(3)
            assert [seed for _, _, seed in forks] == [1, 2, 3]
            assert backend.failed_fork_vm_seconds == 0
            assert [child._sandbox.traffic_access_token for child, _, _ in forks] == ["1", "2", "3"]
            for child, _, _ in forks:
                child.close()
        for sandbox in children:
            sandbox.kill.assert_called_once()
        assert [call.kwargs["timeout"] for call in sdk.create.call_args_list] == [120] * 4
        parent.kill.assert_not_called()
        sdk.delete_snapshot.assert_not_called()


def test_guest_task_mismatch_aborts_without_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = MagicMock()
    guest_task = NOTE_TASK.model_copy(update={"prompt": "Stale guest task."})
    sandbox = _sandbox(guest_task)
    sdk.create.return_value = sandbox
    monkeypatch.setattr(vms, "_sandbox_class", lambda: sdk)
    monkeypatch.setattr(vms, "BrowserDriver", MagicMock())
    with EhrWebEnv([NOTE_TASK], backend=vms.VMBackend(TEMPLATE)) as env:
        with pytest.raises(BackendUnavailableError, match="guest task does not match"):
            env.reset(NOTE_TASK.id)
        with pytest.raises(BackendUnavailableError, match="guest task does not match"):
            env.score()
    sandbox.create_snapshot.assert_not_called()
    sandbox.kill.assert_called_once()


def test_vm_rejects_unbundled_task_before_provisioning(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = MagicMock()
    monkeypatch.setattr(vms, "_sandbox_class", lambda: sdk)
    changed = NOTE_TASK.model_copy(update={"prompt": "Unreviewed fixture."})
    env = EhrWebEnv([changed], backend=vms.VMBackend(TEMPLATE))
    with pytest.raises(ValueError, match="only bundled synthetic"):
        env.reset(changed.id)
    sdk.create.assert_not_called()


def test_sweep_only_removes_expired_earmarked_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    old = now - timedelta(seconds=1)
    future = now + timedelta(seconds=1)
    tag = {"charcot-component": "ehr-web-vm"}
    sdk = MagicMock()
    page = sdk.list.return_value
    page.has_next = True
    snapshots = sdk.list_snapshots.return_value
    snapshots.has_next = True

    def next_vms() -> list[SimpleNamespace]:
        page.has_next = False
        return [
            SimpleNamespace(sandbox_id="expired", end_at=old, metadata=tag),
            SimpleNamespace(sandbox_id="active", end_at=future, metadata=tag),
            SimpleNamespace(sandbox_id="unrelated", end_at=old, metadata={}),
        ]

    def next_snapshots() -> list[SimpleNamespace]:
        snapshots.has_next = False
        return [
            SimpleNamespace(
                snapshot_id="old",
                names=[f"project/charcot-ehr-reset-{int(old.timestamp())}-012345abcdef:default"],
            ),
            SimpleNamespace(
                snapshot_id="future",
                names=[f"project/charcot-ehr-reset-{int(future.timestamp())}-012345abcdef:default"],
            ),
            SimpleNamespace(snapshot_id="unrelated", names=["unrelated:default"]),
        ]

    page.next_items.side_effect = next_vms
    snapshots.next_items.side_effect = next_snapshots
    monkeypatch.setattr(vms, "_sandbox_class", lambda: sdk)
    monkeypatch.setattr(vms, "_sweep_query", lambda: tag)
    assert vms.VMBackend.sweep_orphans(now=now) == (["expired"], ["old"])
    assert sdk.kill.call_args.args == ("expired",)
    assert sdk.delete_snapshot.call_args.args == ("old",)


@pytest.mark.parametrize("mode", ["typed", "pixel"])
@pytest.mark.parametrize("task_id", sorted(TASKS))
@pytest.mark.e2b_live
@requires_e2b
def test_live_vm_reward_parity(task_id: str, mode: str, vm_run_id: str, record_property) -> None:
    task = TASKS[task_id]
    config = EhrWebConfig(action_mode=mode)
    with (
        EhrWebEnv([task], config=config) as local,
        EhrWebEnv([task], config=config, backend=vms.VMBackend(run_id=vm_run_id)) as vm,
    ):
        local_score = run_oracle(local, task_id, seed=41)
        vm_score = run_oracle(vm, task_id, seed=41)
        record_property("local_reward", local_score.value)
        record_property("vm_reward", vm_score.value)
        assert local_score.value == vm_score.value == 1.0
        assert local_score.passed and vm_score.passed


def _chart_hash(env: EhrWebEnv) -> str:
    payload = json.dumps(env._backend.snapshot(), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


@pytest.mark.e2b_live
@requires_e2b
def test_live_vm_forks_restore_and_isolate_chart(vm_run_id: str) -> None:
    config = EhrWebConfig(observation=("a11y",))
    with ExitStack() as stack:
        root = stack.enter_context(
            EhrWebEnv([NOTE_TASK], config=config, backend=vms.VMBackend(run_id=vm_run_id))
        )
        root.reset(NOTE_TASK.id, seed=41)
        reset_hash = _chart_hash(root)
        actions = oracle_plan(NOTE_TASK)[:4]
        for action in actions:
            assert "error" not in root.step(action).info
        assert _chart_hash(root) != reset_hash
        forks = [stack.enter_context(child) for child in root.fork(8)]
        assert all(_chart_hash(child) == reset_hash for child in forks)
        assert len({child.state["episode_id"] for child in forks}) == 8
        for child in forks[:2]:
            for action in actions:
                assert "error" not in child.step(action).info
        assert len({_chart_hash(child) for child in forks[:2]} | {reset_hash}) == 3
        assert all(_chart_hash(child) == reset_hash for child in forks[2:])


@pytest.fixture(scope="module")
def vm_run_id() -> str:
    return os.environ.get("CHARCOT_EHR_VM_RUN_ID", uuid4().hex)
