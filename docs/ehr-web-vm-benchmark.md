# GPU-free EHR browser benchmark

The workload is the original nine browser tasks (`ehr-web-public-001`
through `ehr-web-public-009`), each replayed
with its oracle in typed and pixel modes. Each load point starts and discards
18 independently seeded episodes from one shared queue, so an idle worker
can take the next typed or pixel episode. The same headless viewport and default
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
  immediately after reset. E2B boots, reseeds, and waits for up to eight
  children concurrently from its reset checkpoint, then attaches each ready
  browser on the calling thread. A separate three-group run with `--fork-only`
  measured the parallel implementation; the episode results are from the
  full run. Daytona's native fork clones the live source. Daytona is a
  benchmark-only instance backend, not a new `backend=` string or a
  substitute for the existing reset-state `EhrWebEnv.fork()` contract.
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
| Local | 1 | 23.64 | 392.4 / 455.2 | 632.8 / 741.9 | 191.9 / 297.2 | 1.27 / 7.74 | 0 (VM-only) | 9/9 / 9/9 |
| Local | 4 | 77.40 | 452.7 / 744.9 | 755.2 / 1185.9 | 216.4 / 342.7 | 1.65 / 3.53 | 0 (VM-only) | 9/9 / 9/9 |
| Local | 8 | 119.82 | 668.6 / 949.6 | 1206.2 / 1406.2 | 278.9 / 414.9 | 1.71 / 13.40 | 0 (VM-only) | 9/9 / 9/9 |
| E2B | 1 | 1.97 | 481.8 / 978.5 | 12881.9 / 17754.3 | 1148.7 / 3056.2 | 529.98 / 648.22 | 1.3967 | 9/9 / 9/9 |
| E2B | 4 | 8.60 | 371.5 / 508.1 | 9760.3 / 14343.6 | 1126.9 / 3023.2 | 478.71 / 622.48 | 1.2628 | 9/9 / 9/9 |
| E2B | 8 | 16.36 | 376.3 / 486.5 | 9552.9 / 12417.7 | 1134.3 / 3059.6 | 580.72 / 657.49 | 1.2604 | 9/9 / 9/9 |
| Daytona | 1 / 4 / 8 | — | — | — | — | — | — | Not run: no accessible Linux VM runner |

| Backend | Fork of 8, p50 / p95 | Orphans after sweep | Estimated run spend |
| --- | ---: | ---: | ---: |
| Local | Not applicable | 0 | $0 VM-only |
| E2B | 14.370 / 14.512 s parallel; 35.643 / 36.406 s sequential (3 groups each) | 0 VMs, 0 checkpoints | $0.02651 fork-only; $0.10271 prior full run |
| Daytona | Not measured | No VM or image snapshot created | $0.00 observed VM usage |

The full E2B run shown above used 2,232.89 measured VM-seconds: 1,533.84 for
episodes and 699.04 for sequential forks. The parallel fork-only run used
576.24 VM-seconds. In both runs, all 24 fork children matched their group's
initial FHIR chart. The two runs shown cost an estimated $0.12922 together
and reserved $3.12984 in total ($2.90628 full run + $0.22356 fork-only).
E2B `--fork-only` gives each parent and child a 120 s TTL and reserves
another 60 s per VM for teardown. Including the earlier full run, fork
diagnosis, live isolation test, and $4.00 for Daytona provisioning attempts,
total ledger reservations were $10.25968. Spend figures are usage estimates,
not an invoice. No billing settings were changed.

For this workload, local was faster even though E2B provisioned a VM in under
a second at p50. End-to-end E2B reset and browser actions took substantially
longer than local. These measurements include the client/provider network path
from this host, not a GPU training host. The local and E2B runs were sequential.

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
  listed at $0.000108/GiB-hour. The script uses the selected snapshot's vCPU,
  memory, and disk for its reservation and cost estimates, before storage credits.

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

export CHARCOT_EHR_VM_TEMPLATE=l76wracejiu9sjishfmn:sha256-14d0fc1ff726093f414296e472c9d58adb7eecb1dfd663f84617ed07f343ab04
.venv/bin/python scripts/throughput_ehr_vm.py vm \
  --ledger "$BENCHMARK_LEDGER" --output "$HOME/ehr-vm-e2b.json"

.venv/bin/python scripts/throughput_ehr_vm.py vm --fork-only --fork-groups 3 \
  --ledger "$BENCHMARK_LEDGER" --output "$HOME/ehr-vm-e2b-fork-only.json"
```

For an E2B template whose build metadata is not available to your project,
pass its actual `--vcpu` count and `--memory` in MiB so the budget estimate
uses the correct resources. When metadata is available, it takes precedence.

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
