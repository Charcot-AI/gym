import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from charcot_gym.ehr_web.backends import BackendUnavailableError
from charcot_gym.ehr_web.backends import daytona as backend
from charcot_gym.ehr_web.backends.guest import bundled_tasks, task_digest
from charcot_gym.ehr_web.env import EhrWebConfig, EhrWebEnv
from charcot_gym.ehr_web.state import EhrState

TASK = next(iter(bundled_tasks().values()))


@pytest.fixture
def fake_sdk(monkeypatch):
    sdk = SimpleNamespace(
        SandboxClass=SimpleNamespace(LINUX_VM=SimpleNamespace(value="linux-vm")),
        CreateSandboxFromSnapshotParams=SimpleNamespace,
    )
    monkeypatch.setitem(sys.modules, "daytona", sdk)
    client = MagicMock()
    client.snapshot.get.return_value.sandbox_class = sdk.SandboxClass.LINUX_VM.value
    monkeypatch.setattr(backend, "_client", lambda: client)
    driver = MagicMock()
    monkeypatch.setattr(backend, "BrowserDriver", driver)

    def vm():
        sandbox = MagicMock(
            sandbox_class=sdk.SandboxClass.LINUX_VM.value,
            public=False,
            network_block_all=True,
            labels={},
        )
        sandbox.get_preview_link.return_value = SimpleNamespace(
            url="https://vm.example.test/preview/", token="test-only"
        )

        def run(command, **_kwargs):
            response = {
                "ready": "ws://localhost:9222/devtools/browser/synthetic",
                "task-digest": json.dumps(task_digest(TASK)),
                "state": json.dumps(EhrState(TASK, 7).snapshot()),
            }
            return SimpleNamespace(exit_code=0, result=response.get(command.split()[-1], ""))

        sandbox.process.exec.side_effect = run
        return sandbox

    return client, driver, vm


@pytest.mark.parametrize("isolated", [True, False])
def test_daytona_private_linux_vm_lifecycle(fake_sdk, isolated):
    client, driver, vm = fake_sdk
    sandbox = vm()
    sandbox.network_block_all = isolated
    client.create.return_value = sandbox
    instance = backend.DaytonaBackend("synthetic-image", run_id="unit")
    with EhrWebEnv([TASK], config=EhrWebConfig(observation=()), backend=instance) as env:
        if isolated:
            env.reset(TASK.id, seed=7)
            assert instance.snapshot() == EhrState(TASK, 7).snapshot()
            assert instance.patients() == EhrState(TASK, 7).patients()
            instance.check_alive()
            assert driver.call_args.kwargs["cdp_url"] == (
                "wss://vm.example.test/preview/devtools/browser/synthetic"
            )
            assert driver.call_args.kwargs["cdp_headers"] == {
                "x-daytona-preview-token": "test-only"
            }
        else:
            with pytest.raises(BackendUnavailableError, match="private, isolated Linux VM"):
                env.reset(TASK.id, seed=7)
            sandbox.get_preview_link.assert_not_called()
            sandbox.process.exec.assert_not_called()
        params = client.create.call_args.args[0]
        assert params.snapshot == "synthetic-image"
        assert params.os_user == "gym"
        assert params.network_block_all is True and params.public is False
        assert params.ttl_minutes == backend.TTL_MINUTES
        assert params.labels["charcot-run"] == "unit"
    sandbox.delete.assert_called_once_with(timeout=25, wait=True)


def test_daytona_rejects_container_snapshot_before_provisioning(fake_sdk):
    client, _, _ = fake_sdk
    client.snapshot.get.return_value.sandbox_class = "container"
    with (
        EhrWebEnv([TASK], backend=backend.DaytonaBackend("container-image")) as env,
        pytest.raises(BackendUnavailableError, match="requires a Linux VM image snapshot"),
    ):
        env.reset(TASK.id)
    client.create.assert_not_called()


@pytest.mark.parametrize("failed", [False, True])
def test_daytona_native_forks_reseed_and_clean_up(fake_sdk, failed):
    client, driver, vm = fake_sdk
    parent, child1, child2 = vm(), vm(), vm()
    child2.get_preview_link.return_value.token = "" if failed else "test-only"
    client.create.return_value = parent
    parent.fork.side_effect = [child1, child2]
    instance = backend.DaytonaBackend("synthetic-image", run_id="unit")
    with EhrWebEnv([TASK], config=EhrWebConfig(observation=()), backend=instance) as env:
        env.reset(TASK.id, seed=7)
        if failed:
            with pytest.raises(BackendUnavailableError, match="could not fork"):
                instance.fork(2)
        else:
            children = instance.fork(2)
            assert len({seed for _, _, seed in children}) == 2
            assert driver.call_args.kwargs["restore"] is True
            for child, _, seed in children:
                commands = [call.args[0] for call in child._sandbox.process.exec.call_args_list]
                assert any(command.endswith(f"reseed {seed}") for command in commands)
                child.close()
        child1.delete.assert_called_once()
        child2.delete.assert_called_once()
        parent.delete.assert_not_called()
    parent.delete.assert_called_once()


def test_daytona_sweep_deletes_only_completed_run_children_before_parents(fake_sdk):
    client, _, vm = fake_sdk
    parent, child, other = vm(), vm(), vm()
    parent.name, parent.id = "charcot-ehr-unit-parent-012345abcdef", "parent"
    parent.labels = {"charcot-component": "ehr-web-daytona"}
    child.name, child.id = "charcot-ehr-unit-child-012345abcdef", "child"
    other.name = "charcot-ehr-unrelated-parent-56"
    client.list.side_effect = [[parent, other, child], [other]]
    assert backend.DaytonaBackend.sweep_orphans("unit") == (["child", "parent"], [])
    other.delete.assert_not_called()
