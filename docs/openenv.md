# Connect agents through OpenEnv

The OpenEnv adapter exposes public text and image tasks through a WebSocket environment. Set its environment mode to `ehr-web` to expose browser tasks through HTTP and WebSocket sessions.

## Start the service

Install OpenEnv and the browser extra for local browser sessions, then run the clinical environment on loopback:

```sh
set -e
uv sync --extra openenv --extra ehr-web
uv run --extra openenv --extra ehr-web uvicorn charcot_gym.openenv_adapter:create_app \
  --factory --host 127.0.0.1 --port 8101
```

Alternatively, start the Docker Compose service in browser mode. It uses the same port and binds it to loopback:

```sh
CHARCOT_OPENENV_ENV=ehr-web docker compose up --build openenv
```

Set `CHARCOT_OPENENV_ENV=ehr-web` to select browser tasks. The default mode serves clinical tasks. Set `CHARCOT_OPENENV_MAX_SESSIONS` to cap concurrent sessions; the default is 8 per process. For VM browser sessions, configure `CHARCOT_EHR_BACKEND=vm`, `CHARCOT_EHR_VM_TEMPLATE`, `E2B_API_KEY`, and `CHARCOT_OPENENV_TOKEN`; a token is required for this backend. Launch a VM-backed service with both extras:

```sh
set -e
: "${CHARCOT_EHR_VM_TEMPLATE:?Set the E2B template reference}"
: "${E2B_API_KEY:?Set E2B_API_KEY}"
: "${CHARCOT_OPENENV_TOKEN:?Set CHARCOT_OPENENV_TOKEN}"
CHARCOT_OPENENV_ENV=ehr-web CHARCOT_EHR_BACKEND=vm \
  uv run --extra openenv --extra ehr-web-vm uvicorn charcot_gym.openenv_adapter:create_app \
  --factory --host 127.0.0.1 --port 8101
```

A configured token protects service routes with bearer authentication, while health, metadata, and schema routes remain public.

## Run a WebSocket session

The `GenericEnvClient` exchanges an observation and an action with the adapter. Its action contains a `call` field; the call can be a tool action or a submission:

```python
from openenv.core import GenericEnvClient

with GenericEnvClient(base_url="http://127.0.0.1:8101").sync() as env:
    step = env.reset()
    step = env.step({"call": {"type": "submit"}})
    print(step.reward)
```

This minimal policy submits an empty answer and displays its terminal reward. Replace it with the agent policy used for evaluation.

When token protection is enabled, send `Authorization: Bearer <token>` on the WebSocket connection. For a Python client using `websockets`, pass the header through `additional_headers`.

## Use browser sessions

The `ehr-web` mode accepts `POST /reset` with a public browser `task_id`, optional `seed`, and `action_mode` set to `typed` or `pixel`. It returns a `session_id` and initial observation. Send actions to `POST /step`, read session state from `GET /state/{session_id}`, and request the completed score with `POST /score`. Close a session with `DELETE /sessions/{session_id}`.

An idle browser session expires at the episode timeout. Browser sessions count toward the per-process session limit until they finish, expire, or close.

## Inspect the task manifest

The manifest command reports the package and schema versions and content hashes for each packaged task split:

```sh
uv run charcot-gym manifest
```

The hash covers task definitions and referenced PNG bytes. The default manifest contains public tasks; pass `--tasks-dir` to inspect another task directory. OpenEnv filters to the public split and excludes browser tasks from the clinical WebSocket environment.
