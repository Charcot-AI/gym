"""Run one synthetic EpICL fine-tune on a deadline-limited RunPod GPU."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
from datetime import UTC, datetime
from pathlib import Path
from time import sleep, time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from . import epicl_finetune as finetune

API = "https://api.runpod.io"
GPU = "NVIDIA GeForce RTX 4090"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
MAX_RATE = 1.50
MIN_HOURS = 0.25
MAX_HOURS = 3
REPOSITORY = "https://github.com/Charcot-AI/gym.git"
WATCHDOG = """
import os, time, urllib.request, urllib.error
pod = os.environ['RUNPOD_POD_ID']
key = os.environ.pop('RUNPOD_API_KEY')
open('/tmp/gym-pilot-watchdog', 'w').close()
while time.time() < float(os.environ['PILOT_DEADLINE']):
    time.sleep(2)
request = urllib.request.Request(
    f'https://api.runpod.io/v2/pods/{pod}', method='DELETE',
    headers={'Authorization': 'Bearer ' + key, 'User-Agent': 'Mozilla/5.0'},
)
while True:
    try:
        with urllib.request.urlopen(request, timeout=12):
            break
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            break
    except OSError:
        pass
    time.sleep(3)
"""


def api(method, path, body=None):
    request = Request(
        API + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={
            "Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"],
            "User-Agent": "Mozilla/5.0",
            "Content-Type": "application/json",
        },
        method=method,
    )
    with urlopen(request, timeout=25) as response:
        data = response.read()
    return json.loads(data) if data else None


def remote(pod_id, command):
    response = api(
        "POST",
        f"/v2/pods/{pod_id}/exec",
        {"command": command, "timeoutSeconds": 10},
    )
    if response["exitCode"] != 0:
        raise RuntimeError(f"Pod command failed (exit {response['exitCode']})")
    return response["stdout"]


def terminate(pod_id):
    for attempt in range(3):
        try:
            api("DELETE", f"/v2/pods/{pod_id}")
            return
        except HTTPError as error:
            if error.code == 404:
                return
            if attempt == 2:
                raise
        except OSError:
            if attempt == 2:
                raise
        sleep(2)


def wait_for_watchdog(pod_id, deadline):
    while time() < deadline:
        try:
            remote(pod_id, ["test", "-f", "/tmp/gym-pilot-watchdog"])
            return
        except HTTPError as error:
            if error.code not in (409, 502, 503, 504):
                raise
        except RuntimeError:
            pass
        sleep(6)
    raise TimeoutError("Pod watchdog did not initialize")


def run_job(args, pod_id, deadline):
    branch = shlex.quote(args.branch)
    revision = shlex.quote(args.revision)
    command = (
        f"git clone --depth 1 -b {branch} {REPOSITORY} /workspace/gym && "
        "cd /workspace/gym && "
        f'test "$(git rev-parse HEAD)" = {revision} && '
        "python -m pip install --disable-pip-version-check -e '.[epicl]' && "
        f"python -u -m scripts.epicl_finetune --steps {args.steps} --out /tmp/gym-pilot.json "
        + shlex.join(shlex.split(args.recipe))
    )
    launcher = (
        f"{{ setsid nohup env -u RUNPOD_API_KEY sh -c {shlex.quote(command)}; "
        'echo "$?" > /tmp/gym-pilot-exit; } > /tmp/gym-pilot.log 2>&1 < /dev/null &'
    )
    remote(pod_id, ["sh", "-c", launcher])
    while time() < deadline - 60:
        status = remote(
            pod_id,
            ["sh", "-c", "if test -f /tmp/gym-pilot-exit; then cat /tmp/gym-pilot-exit; fi"],
        ).strip()
        if status:
            log = remote(pod_id, ["tail", "-n", "30", "/tmp/gym-pilot.log"])
            print(log, end="", flush=True)
            if status != "0":
                raise RuntimeError(f"Training exited with code {status}")
            data = json.loads(remote(pod_id, ["cat", "/tmp/gym-pilot.json"]))
            args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            return
        sleep(12)
    raise TimeoutError("Training exceeded its wall-clock budget")


def report_spend(event, pod_id, name, rate, start):
    now = time()
    elapsed = now - start
    print(
        f"{event} pod={pod_id} name={name} gpu={GPU!r} usd_per_hour={rate:.2f} "
        f"started={datetime.fromtimestamp(start, UTC).isoformat()} "
        f"as_of={datetime.fromtimestamp(now, UTC).isoformat()} "
        f"elapsed_seconds={elapsed:.2f} estimated_compute_usd={elapsed * rate / 3600:.4f}",
        flush=True,
    )


def run(args):
    quote = api(
        "POST",
        "/graphql",
        {"query": "query { myself { clientBalance } gpuTypes { id securePrice } }"},
    )["data"]
    rate = float(next(gpu["securePrice"] for gpu in quote["gpuTypes"] if gpu["id"] == GPU))
    balance = float(quote["myself"]["clientBalance"])
    if not 0 < rate <= MAX_RATE or balance < MAX_RATE * args.hours:
        raise ValueError("Account balance or GPU quote is outside the pilot limits")
    name = f"epicl-clin-pilot-{uuid4().hex[:12]}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pod_id = None
    actual_rate = rate
    start = time()
    deadline = start + args.hours * 3600
    try:
        pod = api(
            "POST",
            "/v2/pods",
            {
                "name": name,
                "cloud": "SECURE",
                "image": IMAGE,
                "gpu": {"id": GPU, "count": 1},
                "disk": 40,
                "entrypoint": ["python", "-u", "-c"],
                "cmd": [WATCHDOG],
                "env": {
                    "PILOT_DEADLINE": str(int(deadline)),
                },
            },
        )
        pod_id = pod["id"]
        actual_rate = float(pod["cost"])
        report_spend("created", pod_id, name, actual_rate, start)
        if not 0 < actual_rate <= MAX_RATE:
            raise ValueError("Provisioned rate exceeds the pilot limit")
        wait_for_watchdog(pod_id, min(deadline - 60, start + 240))
        run_job(args, pod_id, deadline)
    finally:
        if pod_id:
            terminate(pod_id)
            report_spend("terminated", pod_id, name, actual_rate, start)
        else:
            for candidate in api("GET", "/v2/pods")["pods"]:
                if candidate["name"] == name:
                    terminate(candidate["id"])
                    report_spend(
                        "terminated", candidate["id"], name, float(candidate["cost"]), start
                    )


def interrupt(_signal, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--recipe", default="", help="extra epicl_finetune recipe options")
    parser.add_argument("--hours", type=float, default=1, help="pod lifetime, also the watchdog")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    # Pod bootstrap and the watchdog take minutes before training can start.
    if not MIN_HOURS <= args.hours <= MAX_HOURS:
        parser.error(f"--hours must lie in [{MIN_HOURS}, {MAX_HOURS}]")
    if not re.fullmatch("[0-9a-f]{40}", args.revision) or not 1 <= args.steps <= 3000:
        parser.error("use a full commit SHA and 1-3000 training steps")
    recipe = shlex.split(args.recipe)
    if {"--device", "--steps", "--out"} & {option.split("=")[0] for option in recipe}:
        parser.error("--recipe sets recipe options only")
    # Reject a bad recipe before a pod is billed.
    finetune.parse_args([*recipe, "--steps", str(args.steps), "--out", str(args.out)])
    signal.signal(signal.SIGTERM, interrupt)
    run(args)


if __name__ == "__main__":
    main()
