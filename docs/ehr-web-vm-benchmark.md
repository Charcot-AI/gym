# Benchmark EHR browser backends

The VM benchmark compares browser task throughput, latency, and cost across local, E2B, and Daytona backends. It replays the bundled synthetic browser tasks in typed and pixel modes with deterministic oracle actions.

## Results (2026-12-01)

Measurements used an Intel Xeon host with 8 logical CPUs and 31.34 GiB RAM, Python 3.13.17, and Playwright 1.64.1. The pinned E2B template used 2 vCPU and 4 GiB. Daytona image registration requested 2 vCPU, 4 GiB, and 10 GiB of disk.

Local Chromium and E2B each scored oracle 1.0 on 18/18 episodes: 9/9 typed and 9/9 pixel.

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

The USD/1,000-episode estimate excludes the separate fork experiment; total run spend includes it. Local cost is VM-only and excludes the host's opportunity cost.

The full E2B run used 2,232.89 measured VM-seconds: 1,533.84 for episodes and 699.04 for sequential forks. The parallel fork-only run used 576.24 VM-seconds. All 24 fork children matched their group's initial FHIR chart. The two runs cost an estimated $0.12922 and reserved $3.12984 total ($2.90628 for the full run and $0.22356 for fork-only).

E2B `--fork-only` sets a 120 s TTL for each parent and child and reserves another 60 s per VM for teardown. The ledger also includes fork diagnosis, the live isolation test, and $4.00 for Daytona provisioning attempts; total reservations were $10.25968. Spend figures are estimates, not invoices. Billing settings were unchanged.

Local throughput was higher even though E2B provisioned a VM in under a second at p50. E2B reset and browser actions took longer than local. Measurements include the client/provider network path from this host, not a GPU training host. The local and E2B runs were sequential.

Daytona could not provision a comparator. Its API rejected the Dockerfile build:

> Declarative (Dockerfile) builds are not supported for the 'linux-vm'
> sandbox class; create the snapshot from an image reference (imageName) or
> from a sandbox instead.

The EHR image built from the same Dockerfile and pinned base digest through the Google public mirror after Docker Hub returned HTTP 429. The available GitHub token lacked `write:packages`, accessible project secrets had no alternate token, and the organization secret listing returned HTTP 403. No image was pushed to GHCR. An upload to Daytona's private registry authenticated but timed out on a layer.

The base-VM fallback also failed. Daytona rejected launches from `daytona-vm-medium` in both regions. A snapshot request with a public digest-pinned Ubuntu base returned `No runners are configured in region 'us' for sandbox class 'linux-vm'`. Snapshot creation in `eu` returned `Region eu is not available to the organization`; the organization listed only `us`. This is a provider availability blocker, not a verified credit or free-tier limit. The setup VM sweep found no VMs, and the attempted snapshots were absent. No public EHR image was published or container substituted; Daytona timings and parity remain unmeasured.

### Pricing and budget

Rates were checked on 2026-12-01:

- [E2B pricing](https://e2b.dev/pricing): 2 vCPU at $0.000028/s and 4 GiB at $0.000018/s, totaling $0.000046/s ($0.1656/h); disk is included.
- [Daytona pricing](https://www.daytona.io/pricing): $0.0504 per vCPU-hour and $0.0162 per GiB-hour, totaling $0.1656/h for 2 vCPU and 4 GiB. Storage is $0.000108/GiB-hour. The script uses the selected snapshot's vCPU, memory, and disk for reservations and cost estimates before storage credits.

Use one persistent JSONL ledger for the session. Each paid run reserves a conservative estimate based on episode and fork counts, provider TTL, and one minute of margin per VM. Reservations are not refunded, and the script rejects a run before cumulative reservations reach $45. Include out-of-band image registration and storage in that budget. Do not retry a run stopped by a free-tier or credit limit or add billing.

## Run local measurements

Install browser and provider dependencies. Keep result files and the paid-run ledger outside the repository:

```sh
set -e
uv sync --extra ehr-web-vm --extra ehr-web-daytona
uv run --extra ehr-web-vm --extra ehr-web-daytona playwright install chromium
uv run --extra ehr-web-vm --extra ehr-web-daytona python scripts/throughput_ehr_vm.py local \
  --output "$HOME/ehr-vm-local.json"
```

The local run measures cold startup, reset, step, score, and end-to-end throughput. Oracle scores must pass for the measured episodes.

## Run a paid backend

The script reads resource sizes from the E2B template or Daytona snapshot and estimates usage from its configured provider rates. Paid runs reserve an estimate in `BENCHMARK_LEDGER` before provisioning and stop when the cumulative reservation reaches $45. Keep the ledger at the same path across runs and use a different file for each benchmark output. A run stopped by a provider credit limit or the budget cap must not be retried by adding billing.

For E2B, build a template from the checkout and set the printed template reference:

```sh
set -e
: "${E2B_API_KEY:?Set E2B_API_KEY}"
uv build --wheel
uv run --extra ehr-web-vm python scripts/build_ehr_web_vm.py
```

Run the E2B benchmark with `CHARCOT_EHR_VM_TEMPLATE` set:

```sh
set -e
: "${BENCHMARK_LEDGER:=$HOME/ehr-vm-budget.jsonl}"
: "${CHARCOT_EHR_VM_TEMPLATE:?Set the template reference printed by the build script}"
uv run --extra ehr-web-vm python scripts/throughput_ehr_vm.py vm \
  --ledger "$BENCHMARK_LEDGER" \
  --output "$HOME/ehr-vm-e2b.json"

uv run --extra ehr-web-vm python scripts/throughput_ehr_vm.py vm \
  --fork-only --fork-groups 3 \
  --ledger "$BENCHMARK_LEDGER" \
  --output "$HOME/ehr-vm-e2b-forks.json"
```

If the benchmark cannot read E2B template resource metadata, pass both `--vcpu` and `--memory` in MiB so the estimate uses the template's resources. Template metadata takes precedence when available.

## Register a Daytona image

Build the EHR image from the project wheel and push it to a private registry. Give Daytona read access to the image and configure the Daytona SDK's credentials and target region. Set `EHR_VM_IMAGE_TAG` to the private image tag:

```sh
set -e
: "${EHR_VM_IMAGE_TAG:?Set a private registry image tag}"
uv build --wheel
docker build -f Dockerfile.ehr-web-vm -t "$EHR_VM_IMAGE_TAG" dist
docker push "$EHR_VM_IMAGE_TAG"
```

Set `EHR_VM_IMAGE_DIGEST` to the immutable digest reference printed by the push:

```sh
set -e
: "${EHR_VM_IMAGE_DIGEST:?Set the immutable digest reference reported by docker push}"
uv run --extra ehr-web-daytona python scripts/build_ehr_web_daytona.py \
  --image "$EHR_VM_IMAGE_DIGEST"
```

The registration command prints the snapshot name. Set `CHARCOT_EHR_DAYTONA_SNAPSHOT` to that value before running the benchmark:

```sh
set -e
: "${BENCHMARK_LEDGER:=$HOME/ehr-vm-budget.jsonl}"
: "${CHARCOT_EHR_DAYTONA_SNAPSHOT:?Set the snapshot name printed by registration}"
uv run --extra ehr-web-daytona python scripts/throughput_ehr_vm.py daytona \
  --ledger "$BENCHMARK_LEDGER" \
  --output "$HOME/ehr-vm-daytona.json"
```

After the benchmark exits, delete the snapshot:

```sh
set -e
: "${CHARCOT_EHR_DAYTONA_SNAPSHOT:?Set the snapshot name printed by registration}"
uv run --extra ehr-web-daytona python scripts/build_ehr_web_daytona.py \
  --delete "$CHARCOT_EHR_DAYTONA_SNAPSHOT"
```

The benchmark measures typed and pixel episodes, cold startup, reset, step, score, throughput, VM-seconds, and estimated cost. E2B fork measurements create isolated children from a reset FHIR snapshot. Daytona uses the provider snapshot API for fork measurements; this benchmark backend is separate from the `EhrWebEnv` `backend` options.

## Sweep resources after an interrupted run

Each run records a run ID and sweeps resources on exit. If a process stops before cleanup, pass its run ID to the sweep mode:

```sh
set -e
: "${E2B_API_KEY:?Set E2B_API_KEY}"
RUN_ID="${RUN_ID:?Set the run ID recorded by the benchmark}"
uv run --extra ehr-web-vm python scripts/throughput_ehr_vm.py vm \
  --sweep-run "$RUN_ID" \
  --output "$HOME/ehr-vm-sweep.json"
```

For an interrupted Daytona run, use its credentials and backend:

```sh
set -e
RUN_ID="${RUN_ID:?Set the run ID recorded by the benchmark}"
uv run --extra ehr-web-daytona python scripts/throughput_ehr_vm.py daytona \
  --sweep-run "$RUN_ID" \
  --output "$HOME/ehr-daytona-sweep.json"
```

The sweep output lists removed and remaining resources. A nonzero exit status means at least one resource remains.
