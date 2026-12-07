# EpICL fine-tune recipes

`scripts/epicl_finetune.py` fine-tunes the public Small EpICL checkpoint on synthetic
clinical and cohort worlds and compares joint-total forecasts with the recalibrated public
model and the Bayesian control. Every world is simulated; no patient data is used.

The prespecified gate needs at least a 5% WIS gain and a matched-coverage loss no worse than
2 percentage points against both controls at 6 and 12 rows, with seed-clustered paired
bootstrap intervals. The 3-row result is reported but is not part of the gate.

## Recipe options

| Option | Values | Effect |
|---|---|---|
| `--adapt` | `tail`, `lora`, `full` | Train the public tail, rank-`--lora-rank` adapters on every ICL linear layer plus the GP head, or all weights. |
| `--objective` | `nll`, `crps` | Joint log density of the truth rows, or sample CRPS of the summed query rows. |
| `--truth-rows` | integer | Truth draws scored per world. |
| `--worlds-per-step` | integer | Worlds averaged in each optimizer step. |
| `--prior` | `default`, `dp` | Default simulator parameters, or parameters drawn around them with Laplace noise, as a DP release would be. |
| `--train-contexts` | comma-separated rows | Context sizes cycled during training; repeat a size to weight it. |

## Recommended recipe

```sh
uv run --extra epicl python -m scripts.epicl_finetune --device cpu --steps 3000 \
  --validate-every 250 --adapt lora --lr 1e-4 --objective crps --prior dp \
  --truth-rows 64 --worlds-per-step 4 --train-contexts 3,3,6,12 --out runs/epicl-finetune.json
```

On 36 test seed groups this run passes the gate. WIS and coverage are relative to the
Bayesian control, with 95% intervals:

| Rows | WIS | Coverage |
|---:|---|---|
| 3 | −8.3% [−14.7%, −2.3%] | −3.4 pp [−6.8, −0.2] |
| 6 | −17.2% [−25.5%, −8.4%] | +6.9 pp [+3.6, +10.2] |
| 12 | −12.7% [−17.7%, −7.7%] | +2.5 pp [+1.0, +4.0] |

The gain comes from the creatinine, eGFR, and cohort worlds. HbA1c remains worse than the
Bayesian control at 3 and 6 rows. The control receives each regime's lab step as its variance
floor, which helps most with few rows.

The DP prior spans both shifted test and validation regimes by construction. It matches a
released parameter range; it does not show transfer to regimes outside that range.
