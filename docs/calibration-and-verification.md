# Calibrate packs and verify replayed episodes

Pack calibration compares simulated observations with caller-supplied target samples. Replay verification runs a public task on the server, recomputes its score, and signs a result that can be checked independently.

## Calibrate a pack

Save the pack specification and target samples as JSON, then choose a family supported by the pack. The command requires timezone-aware ISO 8601 values for `--clock` and `--at`:

```sh
set -e
PACK="$HOME/calibration-pack.json"
TARGETS="$HOME/calibration-targets.json"
: "${FAMILY:?Set FAMILY to a family supported by the pack}"
NOW="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
uv run python scripts/maintenance.py calibrate-pack \
  --pack "$PACK" \
  --family "$FAMILY" \
  --targets "$TARGETS" \
  --clock "$NOW" \
  --at "$NOW" \
  --samples 100
```

The target file contains `pack`, `version`, and a nonempty `measurements` list. Each measurement has a coding `system`, `code`, `ucum` unit, and a nonempty list of finite numeric `values`. UCUM is the Unified Code for Units of Measure. The pack ID and version must match the selected pack; each coding-and-unit combination must be unique.

The command prints JSON and writes no artifacts. It generates a reproducible sample for each seed and compares simulated and target values by coding and UCUM unit. Intervals are empirical 5th-to-95th percentile ranges, not confidence intervals. A missing simulated measurement remains visible with a zero count, null mean, and null interval. The report does not gate releases.

## Score probability assertions

Use `brier` for binary squared error or `log_loss` for clipped negative log loss. Each matcher takes an explicit inclusive `max_loss` threshold. Use `abstain` when a verified answer may explicitly route or decline the case; a missing answer does not count as abstention. `Score.reasons` contains ordered assertion results separately from the existing checks.

## Verify and sign a replay

Send `POST /verify` with `schema_version: "charcot.verify/1"`, `task_id`, `task_version`, integer `seed`, and `trajectory`. Each trajectory entry contains an action, an `observation_hash`, and `info`. The server resolves a public non-browser task revision, replays the actions from server-owned task data, and rejects actions after episode termination.

The request's observations and scores do not affect the result. The response contains `schema_version`, a `payload` of kind `eval.result`, and a Base64 `signature`. The payload includes task and runner versions, the seed as a decimal string, `action_hash`, score, and pass status. It excludes gold and assertion diagnostics.

Without assistant-turn data, the action hash covers the parsed action array. When any action has an integer `info.assistant_turn`, the hash covers an object containing `actions` and one matching integer-or-null `assistant_turns` entry per action. The hash uses compact ASCII JSON with stable action order and number types. Results use `charcot.eval.result/1` without assistant turns and `charcot.eval.result/2` when assistant turns are present.

Configure `CHARCOT_SIGNING_KEY` with an unencrypted PKCS#8 Ed25519 PEM, or pass an `Ed25519PrivateKey` to `create_app`. The server canonicalizes the payload with RFC 8785, signs it with Ed25519, and returns the Base64 signature. The private key is never included in the response. An unconfigured signer returns HTTP 503.

The route verifies public text and image tasks. It does not verify private or browser tasks.
