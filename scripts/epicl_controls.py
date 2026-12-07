"""Evaluate public EpICL against simulator predictive distributions on CPU."""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from io import StringIO
from math import sqrt
from pathlib import Path
from statistics import NormalDist, mean, stdev
from time import perf_counter

import numpy as np

from charcot_gym.task import load_tasks
from charcot_gym.tasks.families import clinical_uncertainty as clinical
from charcot_gym.tasks.families import pharma_uncertainty as pharma
from charcot_gym.uncertainty import seeded_draw

CONTEXTS = (3, 6, 12, 32)
CONFIGURATIONS = (
    ("bayes", 1),
    *((size, count) for size in ("small", "large") for count in (1, 4, 16)),
)
FEATURES = {"clinical": ["visit_index"], "cohort": ["source_id", "registration_month"]}
ENDPOINTS = ("hba1c", "creatinine", "egfr", "cohort")
PREDICTIVE_DRAWS = 1024
TRUTH_DRAWS = 4096
LEVELS = (0.5, 0.8, 0.9)


@dataclass
class World:
    """Observed context and simulator outcomes for a synthetic world."""

    name: str
    endpoint: str
    features: np.ndarray
    labels: np.ndarray
    query: np.ndarray
    truth: np.ndarray
    normalization: float
    paired: bool = False


def clinical_world(endpoint, index, parameters=None):
    """Extend a Gym chart with observed analog follow-ups."""
    p = clinical.Parameters() if parameters is None else parameters
    specs = {
        "hba1c": ("next_a1c", p.a1c),
        "creatinine": ("creatinine-worsening", p.creatinine),
        "egfr": ("egfr-worsening", p.egfr),
    }
    scenario, lab = specs[endpoint]
    rng = np.random.default_rng(73451 + index)
    risk = (0.1, 0.4, 0.7)[index % 3] + rng.uniform(0, 0.2)
    case = clinical._Scenario(
        name=scenario,
        lab=lab,
        probability=risk,
        prior=0.5,
        mechanism="persistent-drift",
        context=3,
        missing_rate=0.15,
        repeat=(0.15, 0.9) if endpoint == "hba1c" else None,
    )
    task = clinical._task(621024 + index, index + 1, case, p)
    chart = np.array(
        [
            row["resource"]["valueQuantity"]["value"]
            for row in task["initial_state"]["entry"]
            if row["resource"]["resourceType"] == "Observation"
        ]
    )

    def outcome(shape):
        elevated = rng.random(shape) < risk
        if endpoint == "hba1c":
            support = np.array(task["gold"]["values"])
            return support[3 * elevated.astype(int) + rng.integers(0, 3, size=shape)]
        center = chart[-1] + lab.threshold if endpoint == "creatinine" else lab.threshold
        direction = np.where(
            elevated, -1 if endpoint == "egfr" else 1, 1 if endpoint == "egfr" else -1
        )
        return np.round(center + direction * lab.step * (1 + rng.random(shape)), lab.precision)

    # Larger contexts add observed analog follow-ups rather than revealing forecast labels.
    labels = np.concatenate((chart, outcome(CONTEXTS[-1] - len(chart))))
    truth = outcome((TRUTH_DRAWS, 3))
    return World(
        f"{endpoint}-{index}",
        endpoint,
        np.r_[[-2.0, -1.0, 0.0], np.ones(CONTEXTS[-1] - 3)][:, None],
        labels,
        np.ones((3, 1)),
        truth,
        lab.step,
    )


def cohort_world(index, paired, parameters=None):
    """Generate a Gym cohort history and delayed-arrival truth."""
    p = pharma.Parameters() if parameters is None else parameters
    seed = int(seeded_draw(74179, f"cohort:{index}:{paired}") * 2**32)
    history = np.asarray(pharma._history(seed, p, paired))
    features = np.array([(source, month) for month in range(len(history)) for source in range(2)])
    query = np.array(
        [
            (source, month)
            for month in range(p.horizon)
            for source, delay in enumerate(p.delays)
            if month + delay < p.horizon
        ]
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(history), size=(TRUTH_DRAWS, p.horizon, 1 if paired else 2))
    truth = np.column_stack(
        [history[indices[:, month, 0 if paired else source], source] for source, month in query]
    )
    query[:, 1] += len(history)
    return World(
        f"cohort-{'paired' if paired else 'independent'}-{index}",
        "cohort",
        features,
        history.ravel(),
        query,
        truth,
        4.0,
        paired,
    )


def matrices(world, n):
    """Slice the prefix and align query coordinates."""
    x, q = world.features[:n].copy(), world.query.copy()
    if world.endpoint == "cohort":
        q[:, 1] = q[:, 1] - len(world.labels) // 2 + (n + 1) // 2
    return x, world.labels[:n], q


def bayes(world, n):
    """Sample the transition or cohort model."""
    x, y, q = matrices(world, n)
    rng = np.random.default_rng(101)
    if world.endpoint != "cohort":
        phi = 0.35
        residuals = y[1:] - phi * np.r_[y[:2], np.repeat(y[2], n - 3)]
        floor = world.normalization
        prior_k = 1.0
        prior_mean = (1 - phi) * y[0]
        k = prior_k + len(residuals)
        mu = (prior_k * prior_mean + residuals.sum()) / k
        alpha = 3 + len(residuals) / 2
        beta = 2 * floor**2 + (((residuals - mu) ** 2).sum() + prior_k * (prior_mean - mu) ** 2) / 2
        variance = floor**2 + 1 / rng.gamma(alpha, 1 / beta, PREDICTIVE_DRAWS)
        intercept = rng.normal(mu, np.sqrt(variance / k))
        # Conditional replicate transitions from the same observed index state, not a random walk.
        return rng.normal(
            (intercept + phi * y[2])[:, None],
            np.sqrt(variance)[:, None],
            (PREDICTIVE_DRAWS, len(q)),
        )
    source_rows = [y[x[:, 0] == source] for source in (0, 1)]
    means = np.array([v.mean() for v in source_rows])
    scales = np.sqrt([(12 + ((v - v.mean()) ** 2).sum()) / (len(v) + 3) + 1 for v in source_rows])
    paired = n // 2
    rho = 0.0
    if world.paired and paired >= 3 and all(v[:paired].std() for v in source_rows):
        rho = float(np.corrcoef(source_rows[0][:paired], source_rows[1][:paired])[0, 1])
        rho *= paired / (paired + 4)
    cov = np.outer(scales, scales) * np.array([[1, rho], [rho, 1]])
    shifts = rng.multivariate_normal(np.zeros(2), cov, PREDICTIVE_DRAWS)
    shifts /= np.sqrt([len(v) for v in source_rows])
    shocks = rng.multivariate_normal(
        np.zeros(2), cov, (PREDICTIVE_DRAWS, pharma.Parameters().horizon)
    )
    return np.rint(
        np.maximum(
            0,
            np.column_stack(
                [
                    (means[source] + shifts[:, source] + shocks[:, month - q[0, 1], source])
                    for source, month in q
                ]
            ),
        )
    )


def forecast(world, n, size, estimators):
    """Fit public EpICL in context and sample its joint predictive law."""
    x, y, q = matrices(world, n)
    from epicl import EpICLRegressor

    regressor = EpICLRegressor(
        size=size,
        n_estimators=estimators,
        device="cpu",
        n_jobs=1,
        random_state=0,
    ).fit(x, y)
    draws = regressor.sample_joint(q, n_samples=PREDICTIVE_DRAWS, random_state=0)
    return np.rint(np.maximum(0, draws)) if world.endpoint == "cohort" else draws


def crps(draw, truth):
    """Compute ensemble CRPS averaged over simulator outcomes."""
    ordered = np.sort(draw)
    count = len(ordered)
    rank = np.searchsorted(ordered, truth)
    prefix = np.concatenate(([0.0], np.cumsum(ordered)))
    cross = truth * (2 * rank - count) + prefix[-1] - 2 * prefix[rank]
    half_pair = np.dot(2 * np.arange(count) - count + 1, ordered) / count**2
    return float(cross.mean() / count - half_pair)


def metrics(draw, truth, matched_width=None):
    """Score one empirical predictive distribution."""
    lower, median, upper = np.quantile(draw, [0.05, 0.5, 0.95], method="inverted_cdf")
    width = upper - lower
    wis = 0.5 * np.abs(truth - median).mean()
    for level in LEVELS:
        alpha = 1 - level
        a, b = np.quantile(draw, [alpha / 2, 1 - alpha / 2], method="inverted_cdf")
        score = (b - a) + (2 / alpha) * (np.maximum(a - truth, 0) + np.maximum(truth - b, 0))
        wis += (alpha / 2) * score.mean()
    middle = (lower + upper) / 2
    result = {
        "coverage": np.mean((truth >= lower) & (truth <= upper)),
        "width": width,
        "is90": float(score.mean()),
        "wis": wis / (len(LEVELS) + 0.5),
        "crps": crps(draw, truth),
    }
    if matched_width is not None:
        result["matched"] = np.mean(np.abs(truth - middle) <= matched_width / 2 + 1e-12)
    return result


def recalibrate(draw, factor, *, nonnegative):
    """Scale around the median while preserving the support of cohort counts."""
    center = np.quantile(draw, 0.5, method="inverted_cdf")
    scaled = center + (draw - center) * factor
    return np.maximum(0, scaled) if nonnegative else scaled


def generate_worlds(count):
    """Generate clinical and cohort worlds with matching seed groups."""
    return {
        world.name: world
        for world in (
            [clinical_world(endpoint, i) for endpoint in ENDPOINTS[:-1] for i in range(count)]
            + [cohort_world(i, paired) for paired in (False, True) for i in range(count)]
        )
    }


def run_sweep(world_count, large_ensemble_worlds, *, bayes_only=False):
    """Run the paired CPU sweep and return world-level metric summaries."""
    worlds = generate_worlds(world_count)
    raw = {}
    for size, estimators in CONFIGURATIONS[:1] if bayes_only else CONFIGURATIONS:
        key = f"{size}-{estimators}"
        raw[key] = {}
        limit = large_ensemble_worlds if (size, estimators) == ("large", 16) else world_count
        overall = perf_counter()
        for n in CONTEXTS:
            for name, world in worlds.items():
                if fold_index(name) >= limit:
                    continue
                start = perf_counter()
                draws = bayes(world, n) if size == "bayes" else forecast(world, n, size, estimators)
                elapsed = perf_counter() - start
                if (
                    draws.shape != (PREDICTIVE_DRAWS, len(world.query))
                    or not np.isfinite(draws).all()
                ):
                    raise ValueError(f"Invalid draws for {key}, {name} at context {n}")
                raw[key][n, name] = {"time": elapsed, "draws": draws}
            logging.info("%s n=%s finished, wall=%.2fs", key, n, perf_counter() - overall)
    return summarize(worlds, raw)


def summarize(worlds, raw):
    """Compute world-level metrics and endpoint-held-out width calibration."""
    results = defaultdict(list)
    for model, forecasts in raw.items():
        first = next(iter(forecasts))
        ratios = defaultdict(list)
        for (n, name), row in forecasts.items():
            world = worlds[name]
            for track, forecast, truth in distributions(np.asarray(row["draws"]), world):
                lo, mid, hi = np.quantile(forecast, [0.05, 0.5, 0.95], method="inverted_cdf")
                side = np.where(truth >= mid, hi - mid, mid - lo)
                fold = fold_index(name) % 2
                ratios[n, world.endpoint, track, fold].append(
                    abs(truth - mid) / np.maximum(side, 1e-9)
                )
        factors = {}
        for n in CONTEXTS:
            for endpoint in ENDPOINTS:
                for track in ("row", "total"):
                    for fold in (0, 1):
                        outside = [
                            v
                            for e in ENDPOINTS
                            if e != endpoint
                            for v in ratios[n, e, track, 1 - fold]
                        ]
                        if outside:
                            factors[n, endpoint, track, fold] = float(
                                np.quantile(np.concatenate(outside), 0.9, method="inverted_cdf")
                            )
        for (n, name), row in forecasts.items():
            world = worlds[name]
            baseline = np.asarray(raw["bayes-1"][n, name]["draws"])
            bayesian_tracks = list(distributions(baseline, world))
            for j, (track, forecast, truth) in enumerate(
                distributions(np.asarray(row["draws"]), world)
            ):
                b_lo, b_hi = np.quantile(bayesian_tracks[j][1], [0.05, 0.95], method="inverted_cdf")
                original = metrics(forecast, truth, b_hi - b_lo)
                fold = fold_index(name) % 2
                factor = factors[n, world.endpoint, track, fold]
                calibrated_draws = recalibrate(
                    forecast, factor, nonnegative=world.endpoint == "cohort"
                )
                calibrated = metrics(calibrated_draws, truth, b_hi - b_lo)
                for key, value in calibrated.items():
                    original[f"cal_{key}"] = value
                original["factor"] = factor
                benchmark = metrics(bayesian_tracks[j][1], truth)
                original["delta_matched"] = original["matched"] - benchmark["coverage"]
                for key in ("wis", "crps", "width"):
                    original[f"delta_cal_{key}"] = calibrated[key] - benchmark[key]
                original["bayes_coverage"] = benchmark["coverage"]
                if model == "bayes-1" or (n, name) != first:
                    original["time"] = row["time"]
                for group in (
                    ["all", world.endpoint]
                    if world.endpoint != "cohort"
                    else ["all", "cohort", "-".join(name.split("-")[:2])]
                ):
                    norm = (
                        (
                            world.normalization
                            if track == "row"
                            else world.normalization * sqrt(len(world.query))
                        )
                        if group == "all"
                        else 1
                    )
                    results[model, n, group, track].append(
                        {
                            "seed_group": fold_index(name),
                            **{
                                key: float(
                                    val / norm
                                    if key.removeprefix("delta_").removeprefix("cal_")
                                    in {"is90", "wis", "crps", "width"}
                                    else val
                                )
                                for key, val in original.items()
                            },
                        }
                    )
    output = {}
    for group, rows in sorted(results.items()):
        clusters = defaultdict(list)
        for row in rows:
            clusters[row["seed_group"]].append(row)
        output["|".join(map(str, group))] = {
            "worlds": len(rows),
            "seed_groups": len(clusters),
            **{
                key: list(cluster_estimate(clusters, key))
                for key in sorted(set().union(*rows) - {"seed_group"})
            },
        }
    return output


def fold_index(name):
    """Extract the shared scenario seed index."""
    return int(name.rsplit("-", 1)[1])


def cluster_estimate(clusters, key):
    """Return a mean and seed-clustered standard error."""
    values = [[row[key] for row in rows if key in row] for rows in clusters.values()]
    values = [group for group in values if group]
    sums = np.array([sum(group) for group in values])
    sizes = np.array([len(group) for group in values])
    mean_value = sums.sum() / sizes.sum()
    if len(sizes) < 2:
        return float(mean_value), None
    return float(mean_value), float(
        np.std(sums - sizes * mean_value, ddof=1) * sqrt(len(sizes)) / sizes.sum()
    )


def distributions(draws, world):
    """Extract the first row and the aligned joint total."""
    yield "row", draws[:, 0], world.truth[:, 0]
    yield (
        "total",
        np.sum(draws, axis=1),
        np.sum(world.truth, axis=1),
    )


def reproduce():
    """Score the packaged repeat decisions against exact simulator mass."""

    from epicl import EpICLRegressor

    @lru_cache
    def interval(labels):
        x = np.arange(3, dtype=float)[:, None]
        model = EpICLRegressor(
            size="small",
            n_estimators=1,
            device="cpu",
            n_jobs=1,
            random_state=0,
        ).fit(x, labels)
        draws = model.sample_joint([[3.0]], n_samples=1024, random_state=0)
        return np.quantile(draws[:, 0], [0.05, 0.95], method="inverted_cdf")

    results = []
    for task in load_tasks():
        gold = task.gold
        if gold.get("endpoint") != "next_a1c":
            continue
        labels = tuple(
            row["resource"]["valueQuantity"]["value"]
            for row in task.initial_state["entry"]
            if row["resource"]["resourceType"] == "Observation"
        )
        if len(labels) != 3:
            continue
        center = mean(labels)
        normal = NormalDist(center, max(stdev(labels), abs(center) * 0.03, 0.01) * sqrt(4 / 3))
        p = gold["probability"]
        masses = np.array([(1 - p) / 3] * 3 + [p / 3] * 3)
        truth = np.asarray(gold["values"])
        bounds = interval(labels), [normal.inv_cdf((i + 0.5) / 1024) for i in (51, 972)]
        results.append(
            [[masses[(lo <= truth) & (truth <= hi)].sum(), hi - lo] for lo, hi in bounds]
        )
    logging.info(
        "Packaged HbA1c repeat decisions n=%s [mass, width] for [EpICL, Bayesian]: %s",
        len(results),
        np.mean(results, axis=0).tolist(),
    )


def table(header, rows):
    """Format Markdown table rows."""
    return "\n".join(
        "| " + " | ".join(str(cell) for cell in row) + " |"
        for row in [header, ["---"] * len(header), *rows]
    )


def cell(row, key, *, dec=3, scale=1, se=False):
    """Format a mean and, optionally, its clustered SE."""
    mean_value, stderr = row[key]
    value = f"{mean_value * scale:.{dec}f}"
    if not se:
        return value
    return value + (" ± n/a" if stderr is None else f" ± {stderr * scale:.{dec}f}")


def render_tables(data):
    """Render captured sweep metrics as Markdown tables."""
    output = StringIO()

    def emit(value=""):
        output.write(value + "\n")

    models = [
        m for m in (f"{size}-{count}" for size, count in CONFIGURATIONS) if f"{m}|3|all|row" in data
    ]
    model_display = {"bayes-1": "Bayesian"}
    for track, title in (("row", "First query row"), ("total", "Joint sum")):
        rows = []
        for n in CONTEXTS:
            for model in models:
                r = data[f"{model}|{n}|all|{track}"]
                rows.append(
                    [
                        n,
                        model_display.get(model, model),
                        cell(r, "coverage", scale=100, dec=1, se=True),
                        cell(r, "matched", scale=100, dec=1),
                        cell(r, "width"),
                        cell(r, "is90"),
                        cell(r, "wis"),
                        cell(r, "crps"),
                        cell(r, "cal_coverage", scale=100, dec=1, se=True),
                        cell(r, "cal_width"),
                        cell(r, "cal_wis"),
                        cell(r, "cal_crps"),
                        *([cell(r, "time", dec=4)] if track == "row" else []),
                    ]
                )
        emit(f"### {title}\n")
        emit(
            table(
                [
                    "Rows",
                    "Model",
                    "Cov % ± SE",
                    "Matched %",
                    "Width",
                    "IS90",
                    "WIS",
                    "CRPS",
                    "Cal. cov % ± SE",
                    "Cal. width",
                    "Cal. WIS",
                    "Cal. CRPS",
                    *(["CPU s"] if track == "row" else []),
                ],
                rows,
            )
        )
        emit()
    if len(models) == 1:
        return output.getvalue()
    emit("### Paired differences against the transition Bayesian model\n")
    rows = []
    for n in CONTEXTS:
        for model in models:
            if model == "bayes-1":
                continue
            r, t = (data[f"{model}|{n}|all|{track}"] for track in ("row", "total"))
            rows.append(
                [
                    n,
                    model,
                    r["worlds"],
                    cell(r, "delta_matched", scale=100, dec=1, se=True),
                    cell(r, "delta_cal_wis", se=True),
                    cell(r, "delta_cal_crps", se=True),
                    cell(t, "delta_matched", scale=100, dec=1, se=True),
                    cell(t, "delta_cal_wis", se=True),
                    cell(t, "delta_cal_crps", se=True),
                ]
            )
    emit(
        table(
            [
                "Rows",
                "Model",
                "Worlds",
                "Row Δmatched pp",
                "Row Δcal WIS",
                "Row Δcal CRPS",
                "Sum Δmatched pp",
                "Sum Δcal WIS",
                "Sum Δcal CRPS",
            ],
            rows,
        )
    )
    emit("\n### Transfer calibration by endpoint: Small/1\n")
    rows = []
    for n in CONTEXTS:
        for endpoint in ("hba1c", "creatinine", "egfr", "cohort-independent", "cohort-paired"):
            r, s = (data[f"small-1|{n}|{endpoint}|{track}"] for track in ("row", "total"))
            rows.append(
                [
                    n,
                    endpoint,
                    cell(r, "coverage", scale=100, dec=1),
                    cell(r, "factor", dec=2),
                    cell(r, "cal_coverage", scale=100, dec=1),
                    cell(s, "coverage", scale=100, dec=1),
                    cell(s, "factor", dec=2),
                    cell(s, "cal_coverage", scale=100, dec=1),
                ]
            )
    emit(
        table(
            [
                "Rows",
                "Endpoint",
                "Raw row %",
                "Row factor",
                "Cal. row %",
                "Raw sum %",
                "Sum factor",
                "Cal. sum %",
            ],
            rows,
        )
    )
    return output.getvalue()


def main(argv=None):
    """Run the full sweep, render an existing summary, or reproduce the HbA1c diagnostic."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sweep = commands.add_parser("sweep", help="write summary.json and tables.md")
    sweep.add_argument("--out", type=Path, required=True, help="output directory")
    sweep.add_argument("--worlds", type=int, default=36, help="seed groups per scenario")
    sweep.add_argument(
        "--large-16-worlds", type=int, help="Large/16 subset; defaults to at most 12"
    )
    sweep.add_argument("--bayes-only", action="store_true", help="skip EpICL (requires only NumPy)")
    render = commands.add_parser("render", help="render an existing summary as Markdown")
    render.add_argument("summary", type=Path)
    commands.add_parser("reproduce", help="score the packaged three-row HbA1c diagnostic")
    args = parser.parse_args(argv)

    if args.command == "render":
        data = json.loads(args.summary.read_text(encoding="utf-8"))
        print(render_tables(data["metrics"]), end="")
        return
    if (args.command == "reproduce" or not args.bayes_only) and find_spec("epicl") is None:
        parser.error("install the optional EpICL dependency with uv sync --extra epicl")
    if args.command == "reproduce":
        reproduce()
        return

    limit = args.large_16_worlds if args.large_16_worlds is not None else min(12, args.worlds)
    if not 2 <= limit <= args.worlds:
        parser.error("require 2 <= --large-16-worlds <= --worlds for held-out calibration")
    results = run_sweep(args.worlds, limit, bayes_only=args.bayes_only)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "features": FEATURES,
        "predictive_draws": PREDICTIVE_DRAWS,
        "truth_draws": TRUTH_DRAWS,
        "metrics": results,
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.out / "tables.md").write_text(render_tables(results), encoding="utf-8")


if __name__ == "__main__":
    main()
