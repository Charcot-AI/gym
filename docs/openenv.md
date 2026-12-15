# Connect agents through OpenEnv

The adapter serves public text and image tasks over WebSocket. Set its environment mode to `ehr-web` to add browser tasks and HTTP browser sessions.

## Start the service

Install OpenEnv and the browser extra, then start the clinical service on loopback:

```sh
set -e
uv sync --extra openenv --extra ehr-web
uv run --extra openenv --extra ehr-web uvicorn charcot_gym.openenv_adapter:create_app \
  --factory --host 127.0.0.1 --port 8101
```

For browser tasks, start the Docker Compose service in browser mode:

```sh
CHARCOT_OPENENV_ENV=ehr-web docker compose up --build openenv
```

The default mode serves clinical tasks. `CHARCOT_OPENENV_ENV=ehr-web` selects browser tasks. `CHARCOT_OPENENV_MAX_SESSIONS` sets the per-process session limit, which defaults to 8.

## Run an episode with GenericEnvClient

Install `openenv-core==0.3.0` in the trainer. Each rollout uses one client and one WebSocket connection:

```python
from openenv.core import GenericEnvClient


def rollout(policy, task_id, seed):
    with GenericEnvClient(base_url="http://127.0.0.1:8101").sync() as env:
        step = env.reset(task_id=task_id, seed=seed)
        while not step.done:
            step = env.step({"call": policy(step.observation)})
        return step.reward
```

The policy returns a tool call using the schemas in `observation["tools"]`. A structured answer uses `{"type": "submit", "answer": answer}`. The `images` observation field contains PNG data URIs when tools reveal document pages. Intermediate rewards are zero; terminal reward equals `ClinicalEnv.score().value`. Read episode ID, task ID, progress, and terminal reward with `env.state()` on the same client.

For [care panels](care-panel.md), `observation.session_end` closes the current conversation. When `done` is false, start a fresh conversation with that observation. Do not reset the episode or submit an answer.

The default service serves public text and image tasks. List task IDs with `charcot-gym list`. OpenEnv exposes public tasks only. Episode control at `/reset`, `/step`, and `/state` requires the WebSocket at `/ws`; requests to those HTTP routes return an error.

## Send tokens on WebSocket connections

`GenericEnvClient` 0.3.0 does not expose WebSocket handshake headers. For a token-protected service, use a WebSocket client that supports headers:

```python
import json
import os
from websockets.sync.client import connect

with connect(
    "ws://127.0.0.1:8101/ws",
    additional_headers={"Authorization": f"Bearer {os.environ['CHARCOT_OPENENV_TOKEN']}"},
) as socket:
    socket.send(json.dumps({"type": "reset", "data": {"task_id": "ehr-web-public-001"}}))
    response = json.loads(socket.recv())
```

When configured, the token protects session routes and the `/ws` handshake. Health, metadata, and schema routes remain public. The token is required for VM browser sessions and optional for local browser and clinical sessions.

## Run browser tasks

For a native E2B-backed service, configure the VM template and token before startup:

```sh
set -e
: "${CHARCOT_EHR_VM_TEMPLATE:?Set the E2B template reference}"
: "${E2B_API_KEY:?Set E2B_API_KEY}"
: "${CHARCOT_OPENENV_TOKEN:?Set CHARCOT_OPENENV_TOKEN}"
CHARCOT_OPENENV_ENV=ehr-web CHARCOT_EHR_BACKEND=vm \
  uv run --extra openenv --extra ehr-web-vm uvicorn charcot_gym.openenv_adapter:create_app \
  --factory --host 127.0.0.1 --port 8101
```

For Docker Compose, set the same variables before starting the VM-backed browser service:

```sh
set -e
: "${CHARCOT_EHR_VM_TEMPLATE:?Set the E2B template reference}"
: "${E2B_API_KEY:?Set E2B_API_KEY}"
: "${CHARCOT_OPENENV_TOKEN:?Set CHARCOT_OPENENV_TOKEN}"
export CHARCOT_OPENENV_ENV=ehr-web CHARCOT_EHR_BACKEND=vm
docker compose up --build openenv
```

Browser reset accepts a public `task_id`, optional `seed`, and `action_mode` set to `typed` or `pixel`. Wrap each native action in `{"call": ...}`. `/schema` describes the actions and observations. Observations contain `goal`, `url`, `screenshot` (base64 PNG), `a11y`, `step_count`, and `error`. Check `error` after each step; invalid actions count toward native episode limits. Read the terminal score from the episode state. An unavailable backend raises an execution error and returns `reward: null`. Closing the connection releases the browser and its VM.

The browser service also supports HTTP sessions. `POST /reset` returns a `session_id` and an observation. Send that ID with `POST /step` (`{"session_id": "...", "action": {"call": ...}}`) and `POST /score` (`{"session_id": "..."}`). A successful score response contains `reward`; an unfinished episode returns HTTP 409, and backend failure returns HTTP 503 without a reward. Read progress with `GET /state/{session_id}` and release the session with `DELETE /sessions/{session_id}`.

Idle browser sessions expire at the episode timeout. If a WebSocket closes for inactivity, call `disconnect()` on the OpenEnv client or create a new client before another episode.

## Inspect the public task manifest

Record the manifest with the image digest for each run:

```sh
uv run charcot-gym manifest
```

The manifest reports the installed package version, schema version, and a SHA-256 task-set hash per packaged split. Each hash covers task definitions and referenced image bytes. Pass `--tasks-dir` to inspect another directory. The default manifest contains public tasks, and the clinical WebSocket environment excludes browser tasks.
