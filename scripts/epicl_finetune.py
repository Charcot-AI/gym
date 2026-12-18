"""Fine-tune and gate public EpICL checkpoints on synthetic Gym worlds."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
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
TAIL_PARAMETERS = {"small": 4_863_635, "large": 19_164_323}
GATE = {"minimum_relative_wis_gain": 0.05, "matched_coverage_margin": -0.02}
# Log-scale Laplace noise on released parameters; the DP prior spans both shifted regimes.
DP_LOG_SCALE = 0.25
CRPS_DRAWS = 128


@dataclass(frozen=True)
class Recipe:
    adapt: str = "tail"
    lora_rank: int = 8
    truth_rows: int = 1
    worlds_per_step: int = 1
    prior: str = "default"
    contexts: tuple[int, ...] = CONTEXTS
    lr: float = 3e-5
    objective: str = "nll"
    size: str = "small"
    seed: int = 422


def differentiable_kernel(phi: torch.Tensor, amplitude: torch.Tensor):
    squared = phi.square().sum(-1)
    distance = -2 * (phi @ phi.transpose(-1, -2)) + squared[..., :, None] + squared[..., None, :]
    return (-0.5 * distance.clamp_min(0)).exp() * (
        amplitude[..., :, None] * amplitude[..., None, :]
    )


def scaled_lab(endpoint, multiplier):
    parameters = clinical.Parameters()
    field = "a1c" if endpoint == "hba1c" else endpoint
    lab = getattr(parameters, field)
    return replace(parameters, **{field: replace(lab, step=lab.step * multiplier)})


def make_world(scenario, index, *, regime="default", parameters=None):
    if scenario >= len(ENDPOINTS) - 1:
        if parameters is None:
            parameters = pharma.Parameters()
            if regime == "test":
                parameters = replace(parameters, min_age=55, min_a1c=7.6, delays=(2, 1))
            elif regime == "validation":
                parameters = replace(parameters, min_age=48, min_a1c=7.2, delays=(1, 3))
        return cohort_world(index, bool(scenario % 2), parameters)

    endpoint = ENDPOINTS[scenario]
    if parameters is None and regime != "default":
        parameters = scaled_lab(endpoint, 1.8 if regime == "test" else 0.7)
    return clinical_world(endpoint, index, parameters)


def dp_parameters(scenario, rng):
    """Draw simulator parameters around the defaults as a Laplace-noised release would."""
    if scenario < len(ENDPOINTS) - 1:
        multiplier = np.exp(np.clip(rng.laplace(0, DP_LOG_SCALE), -1, 1))
        return scaled_lab(ENDPOINTS[scenario], float(multiplier))
    default = pharma.Parameters()
    return replace(
        default,
        min_age=int(np.clip(round(default.min_age + rng.laplace(0, 4)), 35, 65)),
        min_a1c=float(np.clip(round(default.min_a1c + rng.laplace(0, 0.3), 1), 6.5, 8.5)),
        delays=(int(rng.integers(1, 4)), int(rng.integers(1, 4))),
    )


def training_world(recipe, rng, index):
    scenario = int(rng.integers(SCENARIOS))
    parameters = dp_parameters(scenario, rng) if recipe.prior == "dp" else None
    return make_world(scenario, SPLITS["train"] + index % 10_000, parameters=parameters)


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


def joint_loss(model, world, context, truth, recipe=Recipe()):
    """Score truth rows of shape (rows, queries) under the joint law, per label.

    nll is the negative joint log density. crps is the sample CRPS of the summed queries,
    scaled like the reported WIS, so training targets the evaluated joint total directly.
    """
    import torch
    from epicl import gp
    from epicl.model import EpICLNet
    from torch.nn.functional import softplus

    x, labels, query = matrices(world, context)
    net = model.fit(x, labels)._net()
    features = torch.as_tensor(
        np.concatenate((model.X_, model.encoder_.transform(query))),
        dtype=torch.float32,
        device=net.device,
    )[None]
    y = torch.as_tensor(model.y_, dtype=torch.float32, device=net.device)[None]
    trunk = EpICLNet.features if recipe.adapt == "tail" else EpICLNet.features.__wrapped__
    g = trunk(net, features, y)
    out = EpICLNet.head.__wrapped__(net, g, context)
    config = net.config
    nu = config["nu_min"] + softplus(net.tail.gp_nu_raw)
    post = gp.posterior(out, y, nu, config["gp_rank"], config["warp_bins"], config["train_jitter"])
    covariance = post["phi"] @ post["phi"].T
    noise = post["s2"] + config["train_jitter"] * (
        covariance.diagonal() + post["s2"]
    ).mean().clamp_min(1)
    factor = torch.linalg.cholesky(covariance + torch.diag(noise))
    df = nu.double() + context
    truth = np.atleast_2d(truth)
    dimension = truth.shape[1]
    if recipe.objective == "crps":
        epsilon = torch.randn(CRPS_DRAWS, dimension, dtype=torch.float64, device=net.device)
        chi2 = torch.distributions.Chi2(df.expand(CRPS_DRAWS)).rsample()
        z = post["mu"] + ((df - 2) / chi2).sqrt()[:, None] * (epsilon @ factor.T)
        draws = gp.unwarp(z.T, post["wp"], config["warp_bins"]).T
        draws = draws * model.y_scale_ + model.y_mean_
        if world.endpoint == "cohort":
            # Match the clipped counts that predict_total scores; rounding has no gradient.
            draws = draws.clamp_min(0)
        totals = draws.sum(1)
        observed = torch.as_tensor(truth.sum(1), dtype=torch.float64, device=net.device)
        spread = (totals[:, None] - totals[None]).abs().mean()
        crps = (totals[:, None] - observed[None]).abs().mean() - spread / 2
        return crps / (world.normalization * np.sqrt(dimension))
    target = torch.as_tensor(
        (truth.T - model.y_mean_) / model.y_scale_, dtype=torch.float64, device=net.device
    )
    z, log_jac = gp.warp(target, post["wp"], config["warp_bins"])
    residual = z - post["mu"][:, None]
    r2 = (residual * torch.cholesky_solve(residual, factor)).sum(0)
    log_pdf = (
        torch.lgamma((df + dimension) / 2)
        - torch.lgamma(df / 2)
        - 0.5 * dimension * torch.log((df - 2) * torch.pi)
        - factor.diagonal().log().sum()
        - (df + dimension) / 2 * torch.log1p(r2 / (df - 2))
    )
    return -(log_pdf + log_jac.sum(0)).mean() / dimension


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
        row = {
            "tuned": tuned[n].mean(axis=(0, 1)).tolist(),
            "scenario_wis_tuned_bayesian": [
                tuned[n][..., 1].mean(0).tolist(),
                benchmark[n][..., 1].mean(0).tolist(),
            ],
        }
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


def add_lora(net, rank):
    """Add trainable low-rank updates to every linear weight of the ICL layers."""
    import torch
    from torch.nn.utils import parametrize

    class LowRank(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            out_features, in_features = weight.shape
            self.down = torch.nn.Parameter(
                torch.randn(rank, in_features, device=weight.device) / rank
            )
            self.up = torch.nn.Parameter(torch.zeros(out_features, rank, device=weight.device))

        def forward(self, weight):
            return weight + self.up @ self.down

    layers = [*net.frozen, *net.tail.layers]
    for layer in layers:
        for module in layer.modules():
            if isinstance(module, torch.nn.Linear):
                parametrize.register_parametrization(module, "weight", LowRank(module.weight))
    return [
        p
        for layer in layers
        for name, p in layer.named_parameters()
        if name.endswith((".down", ".up"))
    ]


def trainable_parameters(net, recipe):
    net.requires_grad_(False).eval()
    if recipe.adapt == "full":
        net.requires_grad_(True)
        return [p for p in net.parameters() if p.requires_grad]
    net.tail.requires_grad_(True)
    tail = list(net.tail.parameters())
    if sum(p.numel() for p in tail) != TAIL_PARAMETERS[recipe.size]:
        raise ValueError(f"Unexpected public {recipe.size} tail")
    if recipe.adapt == "lora":
        net.tail.requires_grad_(False)
        adapters = add_lora(net, recipe.lora_rank)
        net.tail.gp_nu_raw.requires_grad_(True)
        net.tail.head.requires_grad_(True)
        return [*adapters, net.tail.gp_nu_raw, *net.tail.head.parameters()]
    return tail


def train(args, model, validation, recipe=Recipe()):
    import torch
    from epicl import gp

    x, y, _ = matrices(make_world(0, SPLITS["train"]), 6)
    net = model.fit(x, y)._net()
    params = trainable_parameters(net, recipe)
    optimizer = torch.optim.AdamW(params, lr=recipe.lr)
    best, best_score, best_step = None, float("inf"), 0
    rng = np.random.default_rng(recipe.seed)
    started = monotonic()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for item in range(recipe.worlds_per_step):
            index = (step - 1) * recipe.worlds_per_step + item + 1
            world = training_world(recipe, rng, index)
            context = recipe.contexts[index % len(recipe.contexts)]
            target = world.truth[rng.integers(len(world.truth), size=recipe.truth_rows)]
            # The release kernel mutates an intermediate required by autograd.
            with patch.object(gp, "kernel", differentiable_kernel):
                loss = joint_loss(model, world, context, target, recipe)
                (loss / recipe.worlds_per_step).backward()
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
                best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if best is None:
        raise ValueError("No finite validation result")
    net.load_state_dict(best)
    net.requires_grad_(False)
    return best_step


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--validation-seeds", type=int, default=8)
    parser.add_argument("--calibration-seeds", type=int, default=24)
    parser.add_argument("--test-seeds", type=int, default=36)
    parser.add_argument("--adapt", choices=("tail", "lora", "full"), default="tail")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--truth-rows", type=int, default=1)
    parser.add_argument("--worlds-per-step", type=int, default=1)
    parser.add_argument("--prior", choices=("default", "dp"), default="default")
    parser.add_argument("--train-contexts", default="3,6,12")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--objective", choices=("nll", "crps"), default="nll")
    parser.add_argument("--size", choices=tuple(TAIL_PARAMETERS), default="small")
    parser.add_argument("--seed", type=int, default=422)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        contexts = tuple(int(n) for n in args.train_contexts.split(","))
    except ValueError:
        parser.error("--train-contexts takes comma-separated integers")
    if not all(3 <= n <= 32 for n in contexts):
        parser.error("training contexts must lie between 3 and 32 rows")
    recipe = Recipe(
        args.adapt,
        args.lora_rank,
        args.truth_rows,
        args.worlds_per_step,
        args.prior,
        contexts,
        args.lr,
        args.objective,
        args.size,
        args.seed,
    )
    if min(recipe.lora_rank, recipe.truth_rows, recipe.worlds_per_step) < 1 or recipe.lr <= 0:
        parser.error("recipe counts and the learning rate must be positive")
    if recipe.seed < 0:
        parser.error("--seed must be non-negative")
    if args.test_seeds < MIN_TEST_SEED_GROUPS:
        parser.error(f"--test-seeds must be at least {MIN_TEST_SEED_GROUPS} for a gate verdict")
    settings = (args.steps, args.validation_seeds, args.calibration_seeds, args.test_seeds)
    if not all(1 <= count < 10_000 for count in settings) or args.validate_every < 1:
        parser.error("positive counts below 10,000 keep simulator splits disjoint")
    return args, recipe


def main():
    args, recipe = parse_args()
    try:
        import torch
        from epicl import EpICLRegressor
    except ImportError:
        raise SystemExit("install the optional epicl extra") from None
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("device cuda requires a CUDA-enabled PyTorch installation and GPU")
    torch.manual_seed(recipe.seed)
    model = EpICLRegressor(
        size=recipe.size, n_estimators=1, device=args.device, random_state=0, n_jobs=1
    )
    validation = list(eval_worlds("validation", args.validation_seeds))
    calibration = list(eval_worlds("calibration", args.calibration_seeds))
    test = list(eval_worlds("test", args.test_seeds))
    print(f"Prespecified gate: {json.dumps(GATE)}", flush=True)
    public = evaluate(model, test, calibration_factors(model, calibration))
    matched = evaluate(None, test)
    best_step = train(args, model, validation, recipe)
    result = report_gate(evaluate(model, test), public, matched)
    result.update(
        best_step=best_step,
        test_seed_groups=args.test_seeds,
        steps=args.steps,
        recipe={**vars(recipe), "contexts": list(recipe.contexts)},
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
