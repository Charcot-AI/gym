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

On 36 test seed groups this run passes the gate, and it also clears both margins at 3 rows. WIS and coverage are relative to the
Bayesian control, with 95% intervals:

| Rows | WIS | Coverage |
|---:|---|---|
| 3 | −11.9% [−19.4%, −4.7%] | +2.3 pp [+0.2, +4.7] |
| 6 | −21.2% [−29.3%, −13.1%] | +8.9 pp [+6.2, +11.8] |
| 12 | −13.3% [−18.3%, −8.2%] | +3.2 pp [+1.7, +4.6] |

## Replicates

All seven replicates pass the gate. Each row lists the WIS change against the Bayesian control,
with the coverage change in parentheses. The Large runs used `--size large` on one RTX 4090 each.
Each Small run took 20 minutes on 2 CPU threads, and the three Large runs cost US$1.51 in total.

| Model | Seed | 3 rows | 6 rows | 12 rows |
|---|---:|---|---|---|
| Small | 1 | −9.9% (−0.9 pp) | −22.3% (+8.0 pp) | −13.8% (+3.3 pp) |
| Small | 2 | −11.4% (−1.5 pp) | −23.1% (+6.5 pp) | −14.0% (+2.9 pp) |
| Small | 3 | −12.4% (+1.3 pp) | −21.0% (+6.4 pp) | −14.0% (+2.8 pp) |
| Small | 4 | −11.8% (−1.4 pp) | −18.1% (+6.1 pp) | −13.5% (+3.0 pp) |
| Large | 1 | −10.6% (+0.4 pp) | −20.7% (+8.6 pp) | −13.5% (+2.9 pp) |
| Large | 2 | −13.0% (+1.2 pp) | −17.7% (+7.9 pp) | −13.0% (+2.9 pp) |
| Large | 3 | −13.1% (+2.8 pp) | −19.0% (+6.4 pp) | −14.4% (+2.5 pp) |

Every WIS interval excludes zero. At 3 rows, which lies outside the gate, the coverage point
estimates sit within the −2 pp margin, but six of the seven intervals reach below it. Large
does not improve on Small for this recipe.

The gain comes from the creatinine, eGFR, and cohort worlds. HbA1c remains worse than the
Bayesian control at 3 and 6 rows. The control receives each regime's lab step as its variance
floor, which helps most with few rows.

The DP prior spans both shifted test and validation regimes by construction. It matches a
released parameter range; it does not show transfer to regimes outside that range.
