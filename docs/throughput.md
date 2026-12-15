# Measure oracle throughput

The throughput runner replays public task actions through local, HTTP, OpenEnv, and browser environments. It uses deterministic oracle actions, checks each episode score, and makes no model calls.

Measured on 2026-12-01 on one Ubuntu VM with an Intel Xeon Processor, 8 logical cores available to the process, and 31.34 GiB RAM. Docker ran on the same VM using the stock non-root image targets. These loopback replay measurements exclude model inference, external network latency, TLS, and deployment overhead.

## Results

Latencies are p50 / p95 in milliseconds. HTTP and OpenEnv each use one Uvicorn process in this table.

| Path | Workers | VM reset | VM step | VM score | VM ep/min/worker | Docker reset | Docker step | Docker score | Docker ep/min/worker |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ClinicalEnv | 1 | 0.60 / 11.99 | 0.33 / 1.22 | 4.29 / 19.55 | 2,947.0 | 0.39 / 4.96 | 0.28 / 0.75 | 2.21 / 13.16 | 5,429.8 |
| HTTP | 1 | 2.20 / 7.51 | 1.63 / 2.33 | 5.26 / 16.16 | 1,529.4 | 2.22 / 6.98 | 1.59 / 2.58 | 5.15 / 14.62 | 1,520.9 |
| OpenEnv WebSocket | 1 | 1.60 / 10.79 | 1.35 / 2.40 | 5.51 / 32.98 | 1,555.3 | 1.38 / 8.85 | 1.19 / 2.00 | 4.52 / 25.41 | 1,943.2 |
| OpenEnv WebSocket | 4 | 11.83 / 26.53 | 4.76 / 21.11 | 12.52 / 46.04 | 426.3 | 6.40 / 19.24 | 4.05 / 15.46 | 9.71 / 32.38 | 533.3 |
| OpenEnv WebSocket | 8 | 18.54 / 61.71 | 12.35 / 53.05 | 20.33 / 74.35 | 168.9 | 13.78 / 30.89 | 9.07 / 30.69 | 14.84 / 40.16 | 261.5 |
| EhrWebEnv | 1 | 782.48 / 855.22 | 221.20 / 287.72 | 75.34 / 99.58 | 25.9 | 752.31 / 888.11 | 226.51 / 281.69 | 69.50 / 95.05 | 26.0 |

The [JSON output](throughput-results.json) includes workload IDs, dependency versions, sample counts, and elapsed wall time. The VM uses the repository lock file; Docker uses dependencies resolved by the stock Dockerfile. Each row is one batch on this host.

## OpenEnv scaling

OpenEnv 0.3.0 runs synchronous resets and steps in one executor thread per WebSocket session. Those threads share the CPython GIL. In a GIL-only profile with 8 sessions, 1,032 samples landed in session executors and 134 in the WebSocket handler, including 44 for wire serialization. Deep copies appeared in 736 executor samples. The largest Gym call sites were `FHIRStore.snapshot()` (241), resource copies in the store constructor (131), tool schema copies (105), and a second copy of the seed bundle on reset (88). The session lock guards creation and cleanup, outside reset, step, and score.

The optimized reset relies on the store constructor to isolate seed resources and serializes the initialized store directly for the unchanged-state check. It reuses validated tool schemas for the initial observation. Verifiers still receive detached final-state bundles. All measured oracle rewards were 1.0 before and after.

Eight sessions replayed the same 640 episodes in each VM run. The throughput columns show aggregate episodes per minute.

| Uvicorn processes | Sessions/process | Before | After | After ep/min/worker | After reset p50 / p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 1,445.4 | 1,603.8 | 200.5 | 17.58 / 44.35 |
| 4 | 2 | 4,073.0 | 6,238.7 | 779.8 | 3.55 / 18.19 |
| 8 | 1 | 6,086.1 | 8,844.3 | 1,105.5 | 2.59 / 17.65 |

Start with one OpenEnv process per available logical core. For eight concurrent sessions on an eight-core host, use eight one-process containers and distribute the eight persistent WebSocket connections evenly. Set `CHARCOT_OPENENV_MAX_SESSIONS=1` per container for this layout. The scaling runs used independently addressed processes on the VM. Include the load balancer and container CPU limits when sizing a deployment.

## Run the benchmark

Install the optional services and Chromium before measuring:

```sh
set -e
EPISODES=100
BROWSER_EPISODES=27
OPENENV_WORKERS="1 2 4 8"
uv run --extra openenv --extra ehr-web playwright install chromium
uv run --extra openenv --extra ehr-web python scripts/throughput.py \
  --modes clinical http --episodes "$EPISODES" > "$HOME/throughput-http.json"
uv run --extra openenv --extra ehr-web python scripts/throughput.py \
  --modes openenv --episodes "$EPISODES" --openenv-workers $OPENENV_WORKERS \
  > "$HOME/throughput-openenv.json"
uv run --extra openenv --extra ehr-web python scripts/throughput.py \
  --modes browser --browser-episodes "$BROWSER_EPISODES" > "$HOME/throughput-browser.json"

for target in default openenv ehr-web; do
  docker build --target "$target" --tag "charcot-gym-throughput:$target" .
done
docker run --rm --init --network none \
  -v "$PWD/scripts/throughput.py:/bench/throughput.py:ro" \
  charcot-gym-throughput:default python /bench/throughput.py \
  --modes clinical http --episodes "$EPISODES" > "$HOME/throughput-docker-default.json"
docker run --rm --init --network none \
  -v "$PWD/scripts/throughput.py:/bench/throughput.py:ro" \
  charcot-gym-throughput:openenv python /bench/throughput.py \
  --modes openenv --episodes "$EPISODES" > "$HOME/throughput-docker-openenv.json"
docker run --rm --init --network none \
  -v "$PWD/scripts/throughput.py:/bench/throughput.py:ro" \
  charcot-gym-throughput:ehr-web python /bench/throughput.py \
  --modes browser --browser-episodes "$BROWSER_EPISODES" > "$HOME/throughput-docker-ehr-web.json"
```

The `--modes` choices are `clinical`, `http`, `openenv`, and `browser`. `--episodes` controls tool episodes per worker; `--browser-episodes` controls browser episodes. OpenEnv workers are concurrent WebSocket sessions, and `--openenv-processes` sets the number of Uvicorn processes that share them.

## Read the measurements

The JSON record includes Python and package versions, task IDs, action counts, hardware details, throughput, and latency summaries. The saved sample is [throughput-results.json](throughput-results.json); it records package version `1.1.0`. Compare it only with runs using the same package version and workload. The runner checks oracle scores before including an episode in the measurements.

Task membership comes from each task's `split` field. A task ID containing `heldout` can still belong to the public split; the benchmark selects public tasks by split and does not load private task data.
