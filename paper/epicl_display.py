"""Render the committed EpICL replicate table as LaTeX."""

import re
import sys
from pathlib import Path

from aggregate_results import load, save, synthetic, tex

_HEADER = "| Model | Seed | 3 rows | 6 rows | 12 rows |"
_METRIC = re.compile(r"([+-]\d+\.\d+)% \(([+-]\d+\.\d+) pp\)")
_CONTEXTS = (3, 6, 12)


def _parse_metric(value):
    match = _METRIC.fullmatch(value.replace("\N{MINUS SIGN}", "-"))
    if match is None:
        raise ValueError(f"Invalid EpICL replicate cell: {value!r}")
    return match.groups()


def _normalize(source):
    section = source.split("\n## Replicates\n", 1)[1].split("\n## ", 1)[0]
    lines = iter(section.splitlines())
    for line in lines:
        if line == _HEADER:
            break
    else:
        raise ValueError("Missing EpICL replicate table")
    next(lines)

    rows = []
    for line in lines:
        if not line:
            break
        model, seed, *metrics = (cell.strip() for cell in line.strip("|").split("|"))
        if model not in {"Small", "Large"} or not seed.isdecimal() or len(metrics) != 3:
            raise ValueError(f"Invalid EpICL replicate row: {line!r}")
        estimates = {}
        for context, metric in zip(_CONTEXTS, metrics, strict=True):
            wis, coverage = map(float, _parse_metric(metric))
            estimates[f"WIS change ({context} rows)"] = dict(value=wis, n=None, interval=None)
            estimates[f"Coverage change ({context} rows)"] = dict(
                value=coverage, n=None, interval=None
            )
        rows.append(
            dict(
                model=model,
                target="Joint-total forecasts",
                population=seed,
                status="complete",
                metrics=estimates,
            )
        )
    return synthetic(rows)


def _render(data):
    rows = []
    points = []
    wis_by_context = {
        context: [row["metrics"][f"WIS change ({context} rows)"]["value"] for row in data["rows"]]
        for context in _CONTEXTS
    }
    best = {context: min(scores) for context, scores in wis_by_context.items()}
    for index, row in enumerate(data["rows"], start=1):
        cells = [tex(row["model"]), tex(row["population"])]
        for context in _CONTEXTS:
            wis = row["metrics"][f"WIS change ({context} rows)"]["value"]
            coverage = row["metrics"][f"Coverage change ({context} rows)"]["value"]
            points.append(rf"\EpICLPoint{{{context}}}{{{index}}}{{{wis:g}}}")
            score = rf"\({wis:+.1f}\%\)"
            if wis == best[context]:
                score = rf"{{\boldmath {score}}}"
            cells.append(rf"{score} (\({coverage:+.1f}\) pp)")
        rows.append(" & ".join(cells) + r" \\")
    ranges = []
    for name, context in zip(("Three", "Six", "Twelve"), _CONTEXTS, strict=True):
        values = wis_by_context[context]
        bounds = rf"\({min(values):+.1f}\%\) to \({max(values):+.1f}\%\)"
        ranges.append(rf"\newcommand{{\EpICL{name}WIS}}{{{bounds}}}")
    return "\n".join(
        [
            *ranges,
            r"\newcommand{\EpICLTable}{%",
            *rows,
            "}",
            r"\newcommand{\EpICLPlot}{%",
            *points,
            "}",
            "",
        ]
    )


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:3])
    mode = sys.argv[3:]
    data = (
        load(source) if mode == ["--aggregate"] else _normalize(source.read_text(encoding="utf-8"))
    )
    if mode == ["--normalize"]:
        save(output, data)
    else:
        output.write_text(_render(data), encoding="utf-8")
