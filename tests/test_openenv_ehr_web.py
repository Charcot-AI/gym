import base64
import logging
import os
from importlib import import_module
from threading import Event
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from test_ehr_web_browser import _require_browser

from charcot_gym.ehr_web.actions import Click, Fill
from charcot_gym.ehr_web.backends import BackendUnavailableError, vm
from charcot_gym.ehr_web.backends.guest import bundled_tasks
from charcot_gym.ehr_web.backends.local import LocalBackend
from charcot_gym.ehr_web.browser import BrowserConfig, BrowserDriver
from charcot_gym.ehr_web.env import EhrObservation, EhrWebEnv
from charcot_gym.ehr_web.oracle import oracle_plan
from charcot_gym.ehr_web.state import EhrState
from charcot_gym.task import Task

pytest.importorskip("openenv")
adapter = import_module("charcot_gym.openenv_adapter")

TASKS = bundled_tasks()
NOTE_TASK = next(task for task in TASKS.values() if task.metadata["scenario"] == "note_sign")
AUTH_TOKEN = "test-openenv-token"


def exchange(socket, kind, **data):
    socket.send_json({"type": kind, **({"data": data} if data else {})})
    return socket.receive_json()


def observation(socket, kind, **data):
    message = exchange(socket, kind, **data)
    assert message["type"] == "observation", message
    return message["data"]


def assert_reset(result, task: Task) -> None:
    assert not result["done"]
    assert result["reward"] == 0.0
    assert result["observation"]["goal"] == task.prompt
    assert result["observation"]["a11y"]
    assert result["observation"]["url"].startswith("http://127.0.0.1:")
    assert base64.b64decode(result["observation"]["screenshot"]).startswith(b"\x89PNG\r\n\x1a\n")
    assert result["observation"]["step_count"] == 0
    assert result["observation"]["error"] is None


def assert_oracle(step, task: Task) -> None:
    actions = oracle_plan(task)
    for index, action in enumerate(actions, start=1):
        result = step(action.model_dump(mode="json"))
        assert result["observation"]["error"] is None, result["observation"]["error"]
        assert result["observation"]["step_count"] == index
        assert result["done"] == (index == len(actions))
        assert result["reward"] == (1.0 if result["done"] else 0.0)


@pytest.fixture
def client() -> TestClient:
    with TestClient(adapter.create_app(TASKS.values(), environment="ehr-web")) as client:
        yield client


class _FakeDriver:
    def __init__(self, backend: "_FakeBackend") -> None:
        self.backend = backend
        self.title = "Progress note"
        self.text = ""
        self.note: dict[str, Any] | None = None

    def url(self) -> str:
        return "http://127.0.0.1:8000/schedule"

    def screenshot(self) -> bytes:
        return b"\x89PNG\r\n\x1a\n"

    def accessibility_text(self) -> str:
        return "Synthetic EHR schedule"

    def execute(self, action: Any) -> None:
        if isinstance(action, Fill):
            if action.testid == "note-title":
                self.title = action.text
            elif action.testid == "note-text":
                self.text = action.text
            return
        if not isinstance(action, Click):
            return
        state = self.backend.state
        task = self.backend.task
        if state is None or task is None:
            raise RuntimeError("fake backend is not initialized")
        if action.testid == "note-create":
            self.note = state.draft_note(str(task.gold["patient_id"]), self.title, self.text)
        elif action.testid == "note-request-approval" and self.note is not None:
            state.request_approval(
                "sign-note",
                f"DocumentReference/{self.note['id']}",
                "Approve this note.",
            )
        elif action.testid == "note-sign" and self.note is not None:
            state.sign_note(str(self.note["id"]))


class _FakeBackend:
    def __init__(self, instances: list["_FakeBackend"]) -> None:
        self.state: EhrState | None = None
        self.task: Task | None = None
        instances.append(self)

    def reset(self, task: Task, seed: int, config: BrowserConfig) -> _FakeDriver:
        del config
        self.task = task
        self.state = EhrState(task, seed)
        return _FakeDriver(self)

    def snapshot(self) -> dict[str, Any]:
        if self.state is None:
            raise RuntimeError("fake backend is not initialized")
        return self.state.snapshot()

    def patients(self) -> list[dict[str, Any]]:
        if self.state is None:
            raise RuntimeError("fake backend is not initialized")
        return self.state.patients()

    def check_alive(self) -> None:
        return None

    def close(self) -> None:
        return None


def install_fake_backend(monkeypatch: pytest.MonkeyPatch, instances: list[_FakeBackend]) -> None:
    ehr_web_env = adapter.EhrWebEnv

    def create_ehr_web_env(tasks, *, backend):
        del backend
        return ehr_web_env(tasks, backend=_FakeBackend(instances))

    monkeypatch.setattr(adapter, "EhrWebEnv", create_ehr_web_env)


@pytest.fixture
def token_client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("CHARCOT_OPENENV_TOKEN", raising=False)
    monkeypatch.delenv("CHARCOT_EHR_BACKEND", raising=False)
    monkeypatch.setenv("CHARCOT_OPENENV_TOKEN", AUTH_TOKEN)
    backends: list[_FakeBackend] = []
    install_fake_backend(monkeypatch, backends)
    app = adapter.create_app(TASKS.values(), environment="ehr-web", backend="local")
    with TestClient(app) as client:
        yield client, backends


@pytest.fixture(scope="module")
def local_browser() -> None:
    _require_browser()


def test_vm_backend_requires_token_from_argument_or_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CHARCOT_OPENENV_TOKEN", raising=False)
    monkeypatch.delenv("CHARCOT_EHR_BACKEND", raising=False)
    message = "CHARCOT_OPENENV_TOKEN is required when the EHR backend is vm."
    with pytest.raises(ValueError) as error:
        adapter.create_app(TASKS.values(), environment="ehr-web", backend="vm")
    assert str(error.value) == message

    monkeypatch.setenv("CHARCOT_EHR_BACKEND", "vm")
    with pytest.raises(ValueError) as error:
        adapter.create_app(TASKS.values(), environment="ehr-web")
    assert str(error.value) == message

    monkeypatch.setenv("CHARCOT_OPENENV_TOKEN", AUTH_TOKEN)
    assert adapter.create_app(TASKS.values(), environment="ehr-web").title == (
        "Charcot Gym OpenEnv"
    )


def test_token_argument_overrides_environment_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHARCOT_OPENENV_TOKEN", "environment-token")
    backends: list[_FakeBackend] = []
    install_fake_backend(monkeypatch, backends)
    app = adapter.create_app(
        TASKS.values(), environment="ehr-web", backend="local", token="argument-token"
    )
    with TestClient(app) as client:
        assert (
            client.post(
                "/reset",
                json={"task_id": NOTE_TASK.id},
                headers={"Authorization": "Bearer environment-token"},
            ).status_code
            == 401
        )
        reset = client.post(
            "/reset",
            json={"task_id": NOTE_TASK.id},
            headers={"Authorization": "Bearer argument-token"},
        )
        assert reset.status_code == 200
        assert (
            client.delete(
                f"/sessions/{reset.json()['session_id']}",
                headers={"Authorization": "Bearer argument-token"},
            ).status_code
            == 204
        )


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("post", "/reset"),
        ("post", "/step"),
        ("get", "/state/session"),
        ("post", "/score"),
        ("delete", "/sessions/session"),
        ("post", "/mcp"),
    ],
)
def test_session_http_routes_require_token(token_client, method: str, path: str) -> None:
    client, _ = token_client
    response = getattr(client, method)(path)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_token_middleware_requires_auth_for_unknown_path(token_client) -> None:
    client, _ = token_client
    response = client.get("/not-a-route")
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_root_path_does_not_bypass_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHARCOT_OPENENV_TOKEN", raising=False)
    monkeypatch.setenv("CHARCOT_OPENENV_TOKEN", AUTH_TOKEN)
    backends: list[_FakeBackend] = []
    install_fake_backend(monkeypatch, backends)
    app = adapter.create_app(TASKS.values(), environment="ehr-web", backend="local")
    headers = {"Authorization": f"Bearer {AUTH_TOKEN}"}
    with TestClient(app, root_path="/gym") as client:
        assert client.post("/gym/reset", json={"task_id": NOTE_TASK.id}).status_code == 401
        reset = client.post("/gym/reset", json={"task_id": NOTE_TASK.id}, headers=headers)
        assert reset.status_code == 200
        session_id = reset.json()["session_id"]
        assert client.delete(f"/gym/sessions/{session_id}", headers=headers).status_code == 204


def test_http_auth_allows_oracle_episode_and_keeps_metadata_public(token_client) -> None:
    client, _ = token_client
    headers = {"Authorization": f"Bearer {AUTH_TOKEN}"}
    unauthorized = client.post("/reset", json={"task_id": NOTE_TASK.id})
    assert unauthorized.status_code == 401
    assert unauthorized.headers["www-authenticate"] == "Bearer"
    assert (
        client.post(
            "/reset",
            json={"task_id": NOTE_TASK.id},
            headers={"Authorization": "Bearer wrong-token"},
        ).status_code
        == 401
    )
    for path in (
        "/health",
        "/metadata",
        "/schema",
        "/openapi.json",
        "/docs",
        "/docs/oauth2-redirect",
        "/redoc",
    ):
        assert client.get(path).status_code == 200

    reset = client.post("/reset", json={"task_id": NOTE_TASK.id}, headers=headers)
    assert reset.status_code == 200
    episode = {"session_id": reset.json()["session_id"]}
    try:
        assert_reset(reset.json(), NOTE_TASK)
        for action in oracle_plan(NOTE_TASK):
            response = client.post(
                "/step",
                json=episode | {"action": {"call": action.model_dump(mode="json")}},
                headers=headers,
            )
            assert response.status_code == 200, response.text
        assert client.post("/score", json=episode, headers=headers).json() == {"reward": 1.0}
    finally:
        response = client.delete(f"/sessions/{episode['session_id']}", headers=headers)
        assert response.status_code == 204


@pytest.mark.parametrize("authorization", [None, "Bearer wrong-token"])
def test_websocket_rejects_unauthenticated_handshake_before_session(
    token_client, authorization: str | None
) -> None:
    client, backends = token_client
    headers = {} if authorization is None else {"Authorization": authorization}
    with (
        pytest.raises(WebSocketDisconnect) as error,
        client.websocket_connect("/ws", headers=headers),
    ):
        pytest.fail("unauthenticated WebSocket was accepted")
    assert error.value.code == 1008
    assert backends == []


def test_authenticated_websocket_runs_oracle_episode(token_client) -> None:
    client, _ = token_client
    with client.websocket_connect(
        "/ws", headers={"Authorization": f"Bearer {AUTH_TOKEN}"}
    ) as socket:
        assert_reset(observation(socket, "reset", task_id=NOTE_TASK.id), NOTE_TASK)
        assert_oracle(lambda action: observation(socket, "step", call=action), NOTE_TASK)
        assert exchange(socket, "state")["data"]["reward"] == 1.0


@pytest.mark.parametrize("authorization", [None, "Bearer wrong-token"])
def test_mcp_websocket_rejects_unauthenticated_handshake(
    token_client, authorization: str | None
) -> None:
    client, _ = token_client
    headers = {} if authorization is None else {"Authorization": authorization}
    with (
        pytest.raises(WebSocketDisconnect) as error,
        client.websocket_connect("/mcp", headers=headers),
    ):
        pytest.fail("unauthenticated MCP WebSocket was accepted")
    assert error.value.code == 1008


def test_authenticated_mcp_websocket_connects(token_client) -> None:
    client, _ = token_client
    with client.websocket_connect("/mcp", headers={"Authorization": f"Bearer {AUTH_TOKEN}"}):
        pass


@pytest.mark.usefixtures("local_browser")
@pytest.mark.parametrize("task_id", sorted(TASKS))
@pytest.mark.parametrize("transport", ["ws", "http"])
def test_browser_oracle(client: TestClient, task_id: str, transport: str) -> None:
    task = TASKS[task_id]
    if transport == "ws":
        with client.websocket_connect("/ws") as socket:
            assert_reset(observation(socket, "reset", task_id=task_id, seed=41), task)
            assert_oracle(lambda action: observation(socket, "step", call=action), task)
            state = exchange(socket, "state")
            assert state["type"] == "state"
            assert state["data"]["reward"] == 1.0
    else:
        reset = client.post("/reset", json={"task_id": task_id, "seed": 41}).raise_for_status()
        episode = {"session_id": reset.json()["session_id"]}
        try:
            assert_reset(reset.json(), task)
            assert client.post("/score", json=episode).status_code == 409
            assert_oracle(
                lambda action: (
                    client.post("/step", json=episode | {"action": {"call": action}})
                    .raise_for_status()
                    .json()
                ),
                task,
            )
            assert client.post("/score", json=episode).raise_for_status().json() == {"reward": 1.0}
        finally:
            assert client.delete(f"/sessions/{episode['session_id']}").status_code == 204


@pytest.mark.usefixtures("local_browser")
def test_browser_schema_and_invalid_actions(client: TestClient) -> None:
    schemas = client.get("/schema").raise_for_status().json()
    action = schemas["action"]["properties"]["call"]
    assert set(action["discriminator"]["mapping"]) >= {"left_click", "click", "fill", "submit"}
    with client.websocket_connect("/ws") as socket:
        assert_reset(observation(socket, "reset", task_id=NOTE_TASK.id), NOTE_TASK)
        assert observation(socket, "step", call={"type": "fill"})["observation"]["error"]
        valid = oracle_plan(NOTE_TASK)[0].model_dump(mode="json")
        assert observation(socket, "step", call=valid)["observation"]["error"] is None
        for invalid_count in range(1, 6):
            invalid = {"type": "no_such_action"} if invalid_count % 2 else {"type": "screenshot"}
            result = observation(socket, "step", call=invalid)
            assert result["observation"]["error"]
            assert result["observation"]["step_count"] == invalid_count + 2
            assert result["done"] == (invalid_count == 5)
        assert exchange(socket, "state")["data"]["reward"] == 0.0
        assert_reset(
            observation(socket, "reset", task_id=NOTE_TASK.id, action_mode="pixel"), NOTE_TASK
        )
        assert (
            observation(socket, "step", call={"type": "screenshot"})["observation"]["error"] is None
        )


@pytest.mark.usefixtures("local_browser")
def test_browser_sessions_are_isolated_and_close_on_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed = Event()
    close = LocalBackend.close

    def track_close(backend: LocalBackend) -> None:
        active = backend._driver is not None
        close(backend)
        if active:
            closed.set()

    monkeypatch.setattr(LocalBackend, "close", track_close)
    monkeypatch.setenv("CHARCOT_OPENENV_MAX_SESSIONS", "2")
    with TestClient(adapter.create_app(TASKS.values(), environment="ehr-web")) as client:
        with client.websocket_connect("/ws") as first, client.websocket_connect("/ws") as second:
            assert_reset(
                observation(first, "reset", task_id=NOTE_TASK.id, episode_id="a"), NOTE_TASK
            )
            reset = observation(second, "reset", task_id=NOTE_TASK.id, episode_id="b")
            assert_reset(reset, NOTE_TASK)
            assert client.post("/reset", json={"task_id": NOTE_TASK.id}).status_code == 503
            assert_oracle(lambda action: observation(first, "step", call=action), NOTE_TASK)
            assert exchange(first, "state")["data"]["reward"] == 1.0
            assert exchange(second, "state")["data"] == {
                "episode_id": "b",
                "task_id": NOTE_TASK.id,
                "step_count": 0,
                "done": False,
                "reward": None,
                "error": None,
            }
            untouched = observation(second, "step", call={"type": "submit", "answer": {}})
            assert untouched["done"] and untouched["reward"] == 0.0
            for socket in (second, first):
                closed.clear()
                socket.close()
                assert closed.wait(timeout=5)
        reset = client.post("/reset", json={"task_id": NOTE_TASK.id}).raise_for_status()
        closed.clear()
        session_url = f"/sessions/{reset.json()['session_id']}"
        assert client.delete(session_url).status_code == 204
        assert closed.is_set()
        assert client.delete(session_url).status_code == 404


@pytest.mark.parametrize("transport", ["http", "ws"])
def test_idle_session_releases_capacity(monkeypatch: pytest.MonkeyPatch, transport: str) -> None:
    closed = Event()
    disconnected = Event()
    monkeypatch.setattr(adapter, "EPISODE_TIMEOUT", 0.1)
    monkeypatch.setenv("CHARCOT_OPENENV_MAX_SESSIONS", "1")
    monkeypatch.setattr(
        EhrWebEnv, "reset", lambda *args, **kwargs: EhrObservation("goal", "/", None, None, 0)
    )
    monkeypatch.setattr(EhrWebEnv, "close", lambda self: closed.set())
    app = adapter.create_app(TASKS.values(), environment="ehr-web")

    async def observe_disconnect(scope, receive, send):
        async def track_close(message):
            await send(message)
            if message["type"] == "websocket.close":
                disconnected.set()

        await app(scope, receive, track_close)

    with TestClient(observe_disconnect) as client:
        if transport == "http":
            assert client.post("/reset", json={"task_id": NOTE_TASK.id}).status_code == 200
            assert client.post("/reset", json={"task_id": NOTE_TASK.id}).status_code == 503
            assert closed.wait(timeout=10)
        else:
            with client.websocket_connect("/ws") as socket:
                assert not observation(socket, "reset", task_id=NOTE_TASK.id)["done"]
                assert client.post("/reset", json={"task_id": NOTE_TASK.id}).status_code == 503
                assert disconnected.wait(timeout=10)
                assert socket.receive()["type"] == "websocket.close"
                assert closed.is_set()
        assert client.post("/reset", json={"task_id": NOTE_TASK.id}).status_code == 200


def test_websocket_state_polling_keeps_session_active(monkeypatch: pytest.MonkeyPatch) -> None:
    elapsed = 0.0
    checked = Event()

    def now() -> float:
        if elapsed == 11.0:
            checked.set()
        return elapsed

    server_module = import_module("openenv.core.env_server.http_server")
    monkeypatch.setattr(server_module, "time", SimpleNamespace(time=now))
    monkeypatch.setattr(adapter, "EPISODE_TIMEOUT", 10.0)
    monkeypatch.setenv("CHARCOT_OPENENV_MAX_SESSIONS", "1")
    with (
        TestClient(adapter.create_app(TASKS.values(), environment="ehr-web")) as client,
        client.websocket_connect("/ws") as socket,
    ):
        assert exchange(socket, "state")["type"] == "state"
        elapsed = 6.0
        assert exchange(socket, "state")["type"] == "state"
        elapsed = 11.0
        assert checked.wait(timeout=10)
        assert client.post("/reset", json={"task_id": "missing"}).status_code == 503
        assert exchange(socket, "state")["type"] == "state"


@pytest.mark.parametrize("transport", ["ws", "http"])
@pytest.mark.parametrize("phase", ["reset", "step"])
def test_backend_failure_is_unscored(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    transport: str,
    phase: str,
) -> None:
    if phase == "step":
        request.getfixturevalue("local_browser")

    def unavailable(*args, **kwargs):
        raise BackendUnavailableError("backend interrupted")

    monkeypatch.setattr(LocalBackend, "reset" if phase == "reset" else "check_alive", unavailable)
    if transport == "ws":
        with client.websocket_connect("/ws") as socket:
            result = exchange(socket, "reset", task_id=NOTE_TASK.id)
            if phase == "step":
                assert result["type"] == "observation"
                result = exchange(socket, "step", call={"type": "submit"})
            assert result["type"] == "error"
            assert result["data"]["message"] == "backend interrupted"
            assert "reward" not in result["data"]
            state = exchange(socket, "state")["data"]
            assert state["done"] and state["reward"] is None
            assert state["error"] == "backend interrupted"
    else:
        response = client.post("/reset", json={"task_id": NOTE_TASK.id})
        if phase == "step":
            episode = {"session_id": response.raise_for_status().json()["session_id"]}
            response = client.post("/step", json=episode | {"action": {"call": {"type": "submit"}}})
            score = client.post("/score", json=episode)
            assert score.status_code == 503 and score.json() == {"detail": "backend interrupted"}
        assert response.status_code == 503 and response.json() == {"detail": "backend interrupted"}


@pytest.mark.usefixtures("local_browser")
def test_disconnected_chromium_leaves_episode_unscored(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def disconnect(driver: BrowserDriver, action) -> None:
        driver._browser.new_browser_cdp_session().send("Browser.close")

    monkeypatch.setattr(BrowserDriver, "execute", disconnect)
    with client.websocket_connect("/ws") as socket:
        assert_reset(observation(socket, "reset", task_id=NOTE_TASK.id), NOTE_TASK)
        action = oracle_plan(NOTE_TASK)[0].model_dump(mode="json")
        failed = exchange(socket, "step", call=action)
        assert failed["type"] == "error"
        assert failed["data"]["message"] == "The local EHR browser disconnected."
        assert "reward" not in failed["data"]
        state = exchange(socket, "state")["data"]
        assert state["done"] and state["reward"] is None
        assert state["error"] == failed["data"]["message"]


@pytest.mark.e2b_live
@pytest.mark.skipif(not os.environ.get("E2B_API_KEY"), reason="E2B_API_KEY is not set")
def test_live_vm_openenv(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, record_property
) -> None:
    sdk = vm._sandbox_class()
    run_id = uuid4().hex
    checkpoints = set()

    class TrackedBackend(vm.VMBackend):
        def __init__(self):
            super().__init__(run_id=run_id)

        def _attach(self, *, restore):
            if self._checkpoint is not None:
                checkpoints.add(self._checkpoint)
            return super()._attach(restore=restore)

    monkeypatch.setattr(vm, "VMBackend", TrackedBackend)
    caplog.set_level(logging.INFO, logger=vm.__name__)
    try:
        with (
            TestClient(
                adapter.create_app(TASKS.values(), environment="ehr-web", backend="vm")
            ) as client,
            client.websocket_connect("/ws") as socket,
        ):
            try:
                reset = observation(socket, "reset", task_id=NOTE_TASK.id, seed=41)
                assert_reset(reset, NOTE_TASK)
                assert_oracle(lambda action: observation(socket, "step", call=action), NOTE_TASK)
                state = exchange(socket, "state")
                assert state["type"] == "state", state
                reward = state["data"]["reward"]
                record_property("reward", reward)
                assert reward == 1.0
            finally:
                socket.send_json({"type": "close"})
                assert socket.receive()["type"] == "websocket.close"
    finally:
        vm.VMBackend.sweep_orphans()
        sandboxes = sdk.list(query=vm._sweep_query())
        orphan_count = 0
        while sandboxes.has_next:
            orphan_count += sum(
                info.metadata.get("charcot-run") == run_id for info in sandboxes.next_items()
            )
        snapshots = sdk.list_snapshots()
        while snapshots.has_next:
            orphan_count += sum(
                snapshot.snapshot_id in checkpoints for snapshot in snapshots.next_items()
            )
        record_property("orphans", orphan_count)
        assert orphan_count == 0
        teardowns = [
            record.getMessage() for record in caplog.records if "EHR VM teardown:" in record.msg
        ]
        record_property("vm_teardown", "; ".join(teardowns))
