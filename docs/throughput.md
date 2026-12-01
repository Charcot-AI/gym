# Rollout throughput

Measured on 2026-12-01 on one Ubuntu VM with an Intel Xeon Processor, 8
logical cores available to the process, and 31.34 GiB RAM. Docker ran on the
same VM using the stock non-root image targets. These are loopback replay
measurements without model inference, external network latency, TLS, or
deployment overhead.

## Results

Latencies are p50 / p95 in milliseconds. HTTP and OpenEnv each use one
Uvicorn process in this table.

| Path | Workers | VM reset | VM step | VM score | VM ep/min/worker | Docker reset | Docker step | Docker score | Docker ep/min/worker |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ClinicalEnv | 1 | 0.60 / 11.99 | 0.33 / 1.22 | 4.29 / 19.55 | 2,947.0 | 0.39 / 4.96 | 0.28 / 0.75 | 2.21 / 13.16 | 5,429.8 |
| HTTP | 1 | 2.20 / 7.51 | 1.63 / 2.33 | 5.26 / 16.16 | 1,529.4 | 2.22 / 6.98 | 1.59 / 2.58 | 5.15 / 14.62 | 1,520.9 |
| OpenEnv WebSocket | 1 | 1.60 / 10.79 | 1.35 / 2.40 | 5.51 / 32.98 | 1,555.3 | 1.38 / 8.85 | 1.19 / 2.00 | 4.52 / 25.41 | 1,943.2 |
| OpenEnv WebSocket | 4 | 11.83 / 26.53 | 4.76 / 21.11 | 12.52 / 46.04 | 426.3 | 6.40 / 19.24 | 4.05 / 15.46 | 9.71 / 32.38 | 533.3 |
| OpenEnv WebSocket | 8 | 18.54 / 61.71 | 12.35 / 53.05 | 20.33 / 74.35 | 168.9 | 13.78 / 30.89 | 9.07 / 30.69 | 14.84 / 40.16 | 261.5 |
| EhrWebEnv | 1 | 782.48 / 855.22 | 221.20 / 287.72 | 75.34 / 99.58 | 25.9 | 752.31 / 888.11 | 226.51 / 281.69 | 69.50 / 95.05 | 26.0 |

The [JSON output](throughput-results.json) includes workload IDs, dependency
versions, sample counts, and elapsed wall time. The VM uses the repository lock
file and Docker uses the dependencies resolved by the stock Dockerfile. Treat
the two columns as measurements of their respective runtimes. Each row
reports a single batch on this host.

## OpenEnv scaling

OpenEnv 0.3.0 already runs synchronous resets and steps in one executor thread
per WebSocket session. Those threads share a CPython GIL. In a GIL-only profile
at eight sessions, 1,032 samples landed in the session executors and 134 in the
WebSocket handler, including 44 for wire serialization. Deep copies appeared in
736 executor samples. The largest Gym call sites were `FHIRStore.snapshot()`
(241), resource copies in the store constructor (131), tool schema copies
(105), and a second copy of the entire seed bundle on reset (88). The session
lock guards session creation and cleanup, outside reset, step, and score.

Reset now relies on the store constructor to isolate the seed resources and
serializes the initialized store directly for the unchanged-state check. It
also reuses the validated tool schemas for the initial observation. Verifiers
still receive detached final-state bundles. All measured oracle rewards were
1.0 before and after.

Eight sessions replayed the same 640 episodes in each VM run. The throughput
columns show aggregate episodes per minute.

| Uvicorn processes | Sessions/process | Before | After | After ep/min/worker | After reset p50 / p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 1,445.4 | 1,603.8 | 200.5 | 17.58 / 44.35 |
| 4 | 2 | 4,073.0 | 6,238.7 | 779.8 | 3.55 / 18.19 |
| 8 | 1 | 6,086.1 | 8,844.3 | 1,105.5 | 2.59 / 17.65 |

Start with one OpenEnv process per available logical core. For eight
concurrent sessions on an eight-core host, use eight one-process containers
and distribute the eight persistent WebSocket connections evenly. Set
`CHARCOT_OPENENV_MAX_SESSIONS=1` per container for this layout. The scaling
runs used independently addressed processes on the VM. Include the load
balancer and container CPU limits when sizing the actual deployment.

## Method

- The three tool-use paths cycle the same 10 packaged public text tasks. The
  workload takes the first task by ID per family and difficulty, excluding the
  smoke family. The IPS Summary scenarios marked `heldout` in their IDs are
  in the public split. The browser path cycles all nine packaged public EHR
  tasks with headless Chromium, typed actions, PNG screenshots, and
  accessibility observations. Every replay must complete with an oracle score
  of 1.0.
- Each measured run follows one warmup episode per worker. Tool paths run 100
  episodes per worker and browser runs 27. HTTP and WebSocket each use one
  local Uvicorn process and one persistent connection per worker. OpenEnv
  workers overlap requests and start at different offsets in the same workload.
  Episodes/min/worker is completed episodes divided by elapsed wall time and
  the number of workers. App startup, connection setup, and warmup are outside
  the timed window. Browser reset includes launching Chromium and closing the
  previous browser session.
- Percentiles use nearest rank. Step samples cover non-terminal actions. Score
  is the explicit `ClinicalEnv.score()` or HTTP `POST /score` call, or the
  terminal submit action that returns the reward in OpenEnv and EHR. Browser
  terminal latency includes the verifier and final observation. The JSON also
  records the browser's cached score read and separate submit timings where
  applicable. The HTTP server retains its sessions until exit, so the run
  measures a bounded batch.

## Reproduce

Run these commands from the repository root.

```sh
uv run --python 3.12 --locked --extra openenv playwright install chromium
CHARCOT_OPENENV_MAX_SESSIONS=8 uv run --python 3.12 --locked --extra openenv \
  python scripts/throughput.py --episodes 100 --browser-episodes 27 > throughput-vm.json

for target in default openenv ehr-web; do
  docker build --target "$target" --tag "charcot-gym-throughput:$target" .
done
docker run --rm --init --network none -v "$PWD/scripts/throughput.py:/bench/throughput.py:ro" \
  charcot-gym-throughput:default python /bench/throughput.py \
  --modes clinical http --episodes 100 > throughput-docker-default.json
docker run --rm --init --network none -v "$PWD/scripts/throughput.py:/bench/throughput.py:ro" \
  charcot-gym-throughput:openenv python /bench/throughput.py \
  --modes openenv --episodes 100 > throughput-docker-openenv.json
docker run --rm --init --network none -v "$PWD/scripts/throughput.py:/bench/throughput.py:ro" \
  charcot-gym-throughput:ehr-web python /bench/throughput.py \
  --modes browser --browser-episodes 27 > throughput-docker-ehr-web.json
```

For the eight-session comparison, run this loop on the benchmark revision and
in a clean checkout of the unoptimized revision `c8996d0` with the same
benchmark script copied to its `scripts/` directory. Each process runs an
independent Uvicorn server and the benchmark assigns WebSocket connections
evenly across them.

```sh
for processes in 1 4 8; do
  CHARCOT_OPENENV_MAX_SESSIONS=8 uv run --python 3.12 --locked --extra openenv \
    python scripts/throughput.py --modes openenv --openenv-workers 8 \
    --openenv-processes "$processes" --episodes 80
done
```

The GIL profile used the unoptimized Gym application, a single Uvicorn
process, and 40 episodes per session.

```sh
for workers in 1 8; do
  CHARCOT_OPENENV_MAX_SESSIONS=8 uvx py-spy==0.4.4 record --subprocesses --threads \
    --gil --format raw --output "openenv-profile-$workers.txt" -- \
    .venv/bin/python scripts/throughput.py --modes openenv --openenv-workers "$workers" \
    --episodes 40
done
```
