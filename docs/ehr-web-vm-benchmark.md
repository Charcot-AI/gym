# GPU-free EHR browser benchmark

The workload is all nine browser tasks on the parent branch, each replayed
with its oracle in typed and pixel modes. Each load point starts and discards
18 independently seeded episodes. The same headless viewport and default
screenshot/accessibility observations are used on every backend. No model,
GPU, or real patient data is involved.

## Measurement

- **Cold start** is Playwright initialization and fresh Chromium launch on
  local, or the provider create request through VM readiness on E2B/Daytona.
- **Reset** includes cold start, guest/app initialization, browser attachment,
  and the initial observation. E2B also makes its post-reset checkpoint here.
- **Step** is each non-terminal `EhrWebEnv.step` call, including observation
  creation. Coordinate lookup by the pixel oracle is outside step timings but
  counted in throughput. **Score** is the first, uncached `score()` call
  inside submit, including retrieval of the authoritative FHIR chart.
- **Fork** measures a call returning eight ready CDP connections, excluding
  parent reset, chart equality checks, and cleanup. Each fork is made
  immediately after reset. E2B uses its reset checkpoint; Daytona's native fork
  clones the live source. Daytona is a benchmark-only instance backend, not a
  new `backend=` string or a substitute for the existing reset-state
  `EhrWebEnv.fork()` contract.
- **Episodes/min** includes teardown and the tail of the same 18-episode
  workload at each concurrency. Latencies use nearest-rank percentiles.
- **VM seconds** sum client-observed elapsed time from allocation request
  through deletion, including startup/teardown overhead. The per-1,000
  episode estimate excludes the separate fork experiment; total spend includes
  it. Local cost is VM-only, not the opportunity cost of the host.

## Results (2026-12-01)

The benchmark host was an Intel Xeon with 8 logical CPUs and 31.34 GiB RAM,
using Python 3.13.17 and Playwright 1.64.1. The pinned E2B template was built
for 2 vCPU and 4 GiB. The Daytona image registration requests 2 vCPU, 4 GiB
and 10 GiB disk.

| Backend | Workers | Eps/min | Cold start ms p50 / p95 | Reset ms p50 / p95 | Step ms p50 / p95 | Score ms p50 / p95 | USD / 1,000 eps | Oracle 1.0 typed / pixel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Local | 1 | 22.65 | 388.8 / 842.8 | 650.3 / 1308.0 | 189.0 / 315.3 | 1.42 / 43.74 | 0 (VM-only) | 9/9 / 9/9 |
| Local | 4 | 75.06 | 476.1 / 642.7 | 789.8 / 1061.1 | 225.9 / 338.4 | 1.61 / 2.74 | 0 (VM-only) | 9/9 / 9/9 |
| Local | 8 | 112.58 | 554.8 / 1030.1 | 958.7 / 1539.0 | 279.9 / 461.0 | 1.59 / 5.10 | 0 (VM-only) | 9/9 / 9/9 |
| E2B | 1 | 2.00 | 480.9 / 857.4 | 12197.8 / 15981.3 | 1121.4 / 3051.5 | 509.98 / 651.26 | 1.3710 | 9/9 / 9/9 |
| E2B | 4 | 7.91 | 447.3 / 653.1 | 11604.3 / 14952.8 | 1132.9 / 2992.7 | 512.37 / 636.22 | 1.3124 | 9/9 / 9/9 |
| E2B | 8 | 14.64 | 432.6 / 520.2 | 11091.1 / 15249.9 | 1127.9 / 3010.5 | 545.31 / 631.88 | 1.2838 | 9/9 / 9/9 |
| Daytona | 1 / 4 / 8 | — | — | — | — | — | — | Not run: no accessible Linux VM runner |

| Backend | Fork of 8, p50 / p95 | Orphans after sweep | Estimated run spend |
| --- | ---: | ---: | ---: |
| Local | Not applicable | 0 | $0 VM-only |
| E2B | 35.658 / 35.731 s (3 groups) | 0 VMs, 0 checkpoints | $0.10261 |
| Daytona | Not measured | No VM or image snapshot created | $0.00 observed VM usage |

E2B used 2,230.60 measured VM-seconds: 1,552.42 for episodes and 678.18 for
fork experiments. All 24 fork children matched their group's initial FHIR
chart. E2B reservations were $2.9063, and Daytona provisioning attempts
reserved $4.00, for $6.9063 total. The spend figures are usage estimates, not
an invoice. No billing settings were changed.

For this workload, local was faster even though E2B provisioned a VM in under
a second at p50. End-to-end E2B reset and browser actions took substantially
longer than local. These measurements include the client/provider network path
from this host, not a GPU training host; the local run overlapped the E2B
single-worker run.

Daytona could not provision a comparator. Its API rejected the Dockerfile build:

> Declarative (Dockerfile) builds are not supported for the 'linux-vm'
> sandbox class; create the snapshot from an image reference (imageName) or
> from a sandbox instead.

The EHR image built successfully from the same Dockerfile and pinned base
digest via the Google public mirror after Docker Hub returned HTTP 429. The
available GitHub token lacked `write:packages`, the accessible project
secrets had no alternate token, and the organization secret listing returned
HTTP 403. No image was pushed to GHCR. An alternative upload to Daytona's
private registry authenticated but timed out while uploading a layer.

The base-VM fallback was also blocked: Daytona rejected launches from
`daytona-vm-medium` in both regions. A snapshot request using a public
digest-pinned Ubuntu base returned `No runners are configured in region 'us'
for sandbox class 'linux-vm'`. Snapshot creation in `eu` returned
`Region eu is not available to the organization`, and the organization's
region listing returned only `us`. This is a provider availability blocker,
not a verified credit or free-tier limit. The setup VM sweep found no VMs,
and the attempted snapshots were absent. No public EHR image was published
and no container was substituted; Daytona timings and parity remain unmeasured.

### Pricing and budget

Rates checked **2026-12-01**:

- [E2B pricing](https://e2b.dev/pricing): 2 vCPU at $0.000028/s and 4 GiB at
  $0.000018/s, totaling **$0.000046/s** ($0.1656/h); disk is included.
- [Daytona pricing](https://www.daytona.io/pricing): $0.0504 per vCPU-hour and
  $0.0162 per GiB-hour, totaling $0.1656/h for 2 vCPU and 4 GiB; storage is
  listed at $0.000108/GiB-hour. The script conservatively reserves for all
  10 GiB even if storage credits apply.

Use a single persistent JSONL ledger for the session. Each paid run consumes a
conservative reservation using the episode/fork count, provider TTL and one
minute of margin per VM. Reservations are not refunded, and the script rejects
a run before cumulative reservations reach $45. Count any out-of-band image
registration/storage in that same budget before running it. Do not retry a
run stopped by a free-tier or credit limit or add billing.

## Reproduce

Run from the repository root. Provide provider credentials as environment
variables, not as command-line arguments or saved plaintext.
Set `BENCHMARK_LEDGER` to the existing budget ledger if continuing a prior run.

```sh
uv sync --extra ehr-web-vm --extra ehr-web-daytona
uv run --no-sync playwright install chromium
: "${BENCHMARK_LEDGER:=$HOME/ehr-vm-budget.jsonl}"

uv run --no-sync python scripts/throughput_ehr_vm.py local \
  --output "$HOME/ehr-vm-local.json"

export CHARCOT_EHR_VM_TEMPLATE=l76wracejiu9sjishfmn:sha256-27ae8a44ccace6a6c0b7116bd41ffd753fe5c510fae63514249be313e9669f17
.venv/bin/python scripts/throughput_ehr_vm.py vm \
  --ledger "$BENCHMARK_LEDGER" --output "$HOME/ehr-vm-e2b.json"
```

Once the Daytona organization has access to a Linux VM runner, build from
the same Dockerfile and wheel context as E2B. Set `DAYTONA_TARGET` to the
enabled region and `EHR_VM_IMAGE_TAG` to a private GHCR package/tag.
Authenticate Docker with a credential that can write to the private package,
and register a credential with read access to that package in Daytona's
Docker registry settings. Set `EHR_VM_IMAGE_DIGEST` to the digest reference
reported by the push (`registry/repository@sha256:...`). Reserve image
registration and storage separately from the VM run.

```sh
uv build --wheel
docker build -f Dockerfile.ehr-web-vm -t "$EHR_VM_IMAGE_TAG" dist
# If Docker Hub returns HTTP 429, build from the same digest using the mirror:
# sed '1s#FROM python:#FROM mirror.gcr.io/library/python:#' Dockerfile.ehr-web-vm |
#   docker build -f - -t "$EHR_VM_IMAGE_TAG" dist
docker push "$EHR_VM_IMAGE_TAG"
timeout 950 uv run --no-sync python scripts/build_ehr_web_daytona.py \
  --image "$EHR_VM_IMAGE_DIGEST"
# Set CHARCOT_EHR_DAYTONA_SNAPSHOT to the name printed by the registration.
uv run --no-sync python scripts/throughput_ehr_vm.py daytona \
  --ledger "$BENCHMARK_LEDGER" --output "$HOME/ehr-vm-daytona.json"
uv run --no-sync python scripts/build_ehr_web_daytona.py \
  --delete "$CHARCOT_EHR_DAYTONA_SNAPSHOT"
```

The benchmark sweeps its tagged run in `finally`. If the process is forcibly
killed, recover the printed run ID from the ledger and sweep it explicitly:

```sh
uv run --no-sync python scripts/throughput_ehr_vm.py vm \
  --sweep-run "$RUN_ID" --output "$HOME/ehr-vm-sweep.json"
# Use backend daytona for a Daytona run.
```
