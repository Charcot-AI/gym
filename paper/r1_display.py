"""Render the archived simulation summary as a LaTeX table."""

import json
import sys
from pathlib import Path

from aggregate_results import load, save, synthetic, tex

_METRICS = ("Clinical Brier", "Clinical coverage", "Pharma coverage")


def _normalize(summary):
    rows = []
    for model in summary["models"]:
        clinical = model["families"]["clinical_uncertainty"]["metrics"]
        pharma = model["families"]["pharma_uncertainty"]["metrics"]
        metrics = {
            name: dict(value=metric["mean"], n=metric["n"], interval=None)
            for name, metric in zip(
                _METRICS, (clinical["brier"], clinical["coverage"], pharma["coverage"]), strict=True
            )
        }
        rows.append(
            dict(
                model=model["id"],
                target="Clinical and pharmaceutical forecasts",
                population="Later simulation study",
                status="partial" if model["partial_run"] else "complete",
                metrics=metrics,
            )
        )
    return synthetic(rows)


def _label(row):
    return tex(row["model"].split("/", 1)[-1])


def _render(data):
    models = sorted(data["rows"], key=_label)
    table = []
    for model in models:
        label = _label(model)
        metrics = model["metrics"]
        cells = [label]
        for name in _METRICS:
            metric = metrics[name]
            mean = metric["value"]
            cells.append("None" if mean is None else f"{mean:.3f} ({metric['n']})")
        cells.append(model["status"].capitalize())
        table.append(" & ".join(cells) + r" \\")
    return "\n".join([r"\newcommand{\RoneTable}{%", *table, "}", ""])


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:3])
    mode = sys.argv[3:]
    data = load(source) if mode == ["--aggregate"] else _normalize(json.loads(source.read_text()))
    if mode == ["--normalize"]:
        save(output, data)
    else:
        output.write_text(_render(data), encoding="utf-8")
