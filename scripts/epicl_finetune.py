"""Train and gate the public Small EpICL tail on synthetic Gym worlds."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np

from .epicl_controls import (
    ENDPOINTS,
    PREDICTIVE_DRAWS,
    bayes,
    clinical,
    clinical_world,
    cohort_world,
    matrices,
    metrics,
    pharma,
    recalibrate,
)

if TYPE_CHECKING:
    import torch

CONTEXTS = (3, 6, 12)
MIN_TEST_SEED_GROUPS = 2
SCENARIOS = len(ENDPOINTS) + 1
SPLITS = {"train": 10_000, "validation": 20_000, "calibration": 30_000, "test": 40_000}
TAIL_PARAMETERS = 4_863_635
GATE = {"minimum_relative_wis_gain": 0.05, "matched_coverage_margin": -0.02}


def differentiable_kernel(phi: torch.Tensor, amplitude: torch.Tensor):
    squared = phi.square().sum(-1)
    distance = -2 * (phi @ phi.transpose(-1, -2)) + squared[..., :, None] + squared[..., None, :]
    return (-0.5 * distance.clamp_min(0)).exp() * (
        amplitude[..., :, None] * amplitude[..., None, :]
    )


def make_world(scenario, index, *, regime="default"):
    if scenario >= len(ENDPOINTS) - 1:
        parameters = pharma.Parameters()
        if regime == "test":
            parameters = replace(parameters, min_age=55, min_a1c=7.6, delays=(2, 1))
        elif regime == "validation":
            parameters = replace(parameters, min_age=48, min_a1c=7.2, delays=(1, 3))
        return cohort_world(index, bool(scenario % 2), parameters)

    endpoint = ENDPOINTS[scenario]
    parameters = clinical.Parameters()
    if regime != "default":
        field = "a1c" if endpoint == "hba1c" else endpoint
        lab = getattr(parameters, field)
        multiplier = 1.8 if regime == "test" else 0.7
        parameters = replace(parameters, **{field: replace(lab, step=lab.step * multiplier)})
    return clinical_world(endpoint, index, parameters)


def eval_worlds(split, count):
    for seed_group in range(count):
        for scenario in range(SCENARIOS):
            yield (
                seed_group,
                make_world(
                    scenario,
                    SPLITS[split] + seed_group,
                    regime=split
                    if split in ("validation", "test") and seed_group % 2
                    else "default",
                ),
            )


def joint_loss(model, net, world, context, truth):
    import torch
    from epicl import gp
    from epicl.model import EpICLNet
    from torch.nn.functional import softplus

    x, labels, query = matrices(world, context)
    model.fit(x, labels)
    features = torch.as_tensor(
        np.concatenate((model.X_, model.encoder_.transform(query))),
        dtype=torch.float32,
        device=net.device,
    )[None]
    y = torch.as_tensor(model.y_, dtype=torch.float32, device=net.device)[None]
    target = torch.as_tensor(
        (truth - model.y_mean_) / model.y_scale_, dtype=torch.float64, device=net.device
    )
    g = net.features(features, y)
    out = EpICLNet.head.__wrapped__(net, g, context)
    config = net.config
    nu = config["nu_min"] + softplus(net.tail.gp_nu_raw)
    post = gp.posterior(out, y, nu, config["gp_rank"], config["warp_bins"], config["train_jitter"])
    covariance = post["phi"] @ post["phi"].T
    noise = post["s2"] + config["train_jitter"] * (
        covariance.diagonal() + post["s2"]
    ).mean().clamp_min(1)
    z, log_jac = gp.warp(target[:, None], post["wp"], config["warp_bins"])
    factor = torch.linalg.cholesky(covariance + torch.diag(noise))
    residual = z - post["mu"][:, None]
    r2 = (residual * torch.cholesky_solve(residual, factor)).sum()
    df = nu.double() + context
    dimension = target.numel()
    log_pdf = (
        torch.lgamma((df + dimension) / 2)
        - torch.lgamma(df / 2)
        - 0.5 * dimension * torch.log((df - 2) * torch.pi)
        - factor.diagonal().log().sum()
        - (df + dimension) / 2 * torch.log1p(r2 / (df - 2))
    )
    return -(log_pdf + log_jac.sum()) / dimension


def predict_total(model, world, context):
    x, y, query = matrices(world, context)
    draws = model.fit(x, y).sample_joint(query, n_samples=PREDICTIVE_DRAWS, random_state=0)
    if world.endpoint == "cohort":
        draws = np.rint(np.maximum(0, draws))
    return draws.sum(axis=1)


def calibration_factors(model, worlds):
    factors = {}
    for n in CONTEXTS:
        ratios = {endpoint: [] for endpoint in ENDPOINTS}
        for _, world in worlds:
            draw = predict_total(model, world, n)
            lo, mid, hi = np.quantile(draw, [0.05, 0.5, 0.95], method="inverted_cdf")
            error = world.truth.sum(axis=1) - mid
            side = np.where(error >= 0, hi - mid, mid - lo)
            ratios[world.endpoint].append(abs(error) / np.maximum(side, 1e-9))
        for endpoint in ENDPOINTS:
            others = [ratio for other in ENDPOINTS if other != endpoint for ratio in ratios[other]]
            factors[n, endpoint] = np.quantile(np.concatenate(others), 0.9, method="inverted_cdf")
    return factors


def evaluate(model, worlds, factors=None):
    samples = {n: [] for n in CONTEXTS}
    for n in CONTEXTS:
        for _, world in worlds:
            truth = world.truth.sum(axis=1)
            benchmark = bayes(world, n).sum(axis=1)
            lower, upper = np.quantile(benchmark, [0.05, 0.95], method="inverted_cdf")
            draws = benchmark if model is None else predict_total(model, world, n)
            if factors is not None:
                draws = recalibrate(
                    draws, factors[n, world.endpoint], nonnegative=world.endpoint == "cohort"
                )
            scores = metrics(draws, truth, upper - lower)
            scale = world.normalization * np.sqrt(len(world.query))
            samples[n].append([scores["matched"], scores["wis"] / scale])
        samples[n] = np.asarray(samples[n]).reshape(-1, SCENARIOS, 2)
    return samples


def paired_interval(a, b, rng):
    if len(a) < MIN_TEST_SEED_GROUPS:
        raise ValueError(f"the gate requires at least {MIN_TEST_SEED_GROUPS} test seed groups")
    delta = (a - b).mean(axis=1)
    indices = rng.integers(len(delta), size=(2000, len(delta)))
    interval = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
    return [float(delta.mean()), *interval.tolist()]


def report_gate(tuned, public, benchmark):
    rng = np.random.default_rng(7452)
    by_context = {}
    for n in CONTEXTS:
        row = {"tuned": tuned[n].mean(axis=(0, 1)).tolist()}
        for name, baseline in (("public_calibrated", public), ("bayesian", benchmark)):
            delta = [paired_interval(tuned[n][..., i], baseline[n][..., i], rng) for i in range(2)]
            row[name] = {
                "mean": baseline[n].mean(axis=(0, 1)).tolist(),
                "delta_tuned_minus_control_mean_lo_hi": delta,
            }
        by_context[n] = row
    passes = all(
        comparison["delta_tuned_minus_control_mean_lo_hi"][0][1] >= GATE["matched_coverage_margin"]
        and comparison["delta_tuned_minus_control_mean_lo_hi"][1][2] < 0
        and comparison["delta_tuned_minus_control_mean_lo_hi"][1][0]
        <= -GATE["minimum_relative_wis_gain"] * comparison["mean"][1]
        for n in (6, 12)
        for comparison in (by_context[n]["public_calibrated"], by_context[n]["bayesian"])
    )
    return {"gate": GATE, "go": passes, "metrics": ["matched_coverage", "wis"], "rows": by_context}


def train(args, model, validation):
    import torch
    from epicl import gp

    x, y, _ = matrices(make_world(0, SPLITS["train"]), 6)
    net = model.fit(x, y)._net()
    net.requires_grad_(False).eval()
    net.tail.requires_grad_(True)
    params = list(net.tail.parameters())
    if sum(p.numel() for p in params) != TAIL_PARAMETERS:
        raise ValueError("Unexpected public Small tail")
    optimizer = torch.optim.AdamW(params, lr=3e-5)
    best, best_score, best_step = None, float("inf"), 0
    rng = np.random.default_rng(422)
    started = monotonic()
    for step in range(1, args.steps + 1):
        world = make_world(int(rng.integers(SCENARIOS)), SPLITS["train"] + step)
        context = CONTEXTS[step % len(CONTEXTS)]
        target = world.truth[rng.integers(len(world.truth))]
        optimizer.zero_grad(set_to_none=True)
        # The release kernel mutates an intermediate required by autograd.
        with patch.object(gp, "kernel", differentiable_kernel):
            loss = joint_loss(model, net, world, context, target)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step in (1, args.steps) or step % args.validate_every == 0:
            scores = evaluate(model, validation)
            score = float(np.mean([scores[n][..., 1].mean() for n in (6, 12)]))
            print(
                f"step={step} seconds={monotonic() - started:.1f} val_wis={score:.6f}", flush=True
            )
            if score < best_score:
                best_score, best_step = score, step
                best = {k: v.detach().cpu().clone() for k, v in net.tail.state_dict().items()}
    if best is None:
        raise ValueError("No finite validation result")
    net.tail.load_state_dict(best)
    net.tail.requires_grad_(False)
    return best_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--validation-seeds", type=int, default=8)
    parser.add_argument("--calibration-seeds", type=int, default=24)
    parser.add_argument("--test-seeds", type=int, default=36)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.test_seeds < MIN_TEST_SEED_GROUPS:
        parser.error(f"--test-seeds must be at least {MIN_TEST_SEED_GROUPS} for a gate verdict")
    try:
        import torch
        from epicl import EpICLRegressor
    except ImportError:
        parser.error("install the optional epicl extra")
    settings = (args.steps, args.validation_seeds, args.calibration_seeds, args.test_seeds)
    if not all(1 <= count < 10_000 for count in settings) or args.validate_every < 1:
        parser.error("positive counts below 10,000 keep simulator splits disjoint")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("device cuda requires a CUDA-enabled PyTorch installation and GPU")
    torch.manual_seed(422)
    model = EpICLRegressor(
        size="small", n_estimators=1, device=args.device, random_state=0, n_jobs=1
    )
    validation = list(eval_worlds("validation", args.validation_seeds))
    calibration = list(eval_worlds("calibration", args.calibration_seeds))
    test = list(eval_worlds("test", args.test_seeds))
    print(f"Prespecified gate: {json.dumps(GATE)}", flush=True)
    public = evaluate(model, test, calibration_factors(model, calibration))
    matched = evaluate(None, test)
    best_step = train(args, model, validation)
    result = report_gate(evaluate(model, test), public, matched)
    result.update(best_step=best_step, test_seed_groups=args.test_seeds, steps=args.steps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
