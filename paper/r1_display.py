"""Render the committed clinical summary as LaTeX table rows and plot data."""

import json
import sys
from pathlib import Path


def _interval(values, *, scale=1, digits=3):
    if values[0] is None:
        return "--"
    point, low, high = (f"{value * scale:.{digits}f}" for value in values)
    return f"{point} [{low}, {high}]"


def _render(summary):
    models = sorted(
        summary["models"], key=lambda model: model["families"]["clinical_uncertainty"]["brier"][0]
    )
    rows = []
    plot = []
    for index, model in enumerate(models):
        label = model["label"]
        clinical = model["families"]["clinical_uncertainty"]
        brier = clinical["brier"]
        coverage = clinical["coverage"]
        valid = clinical["valid"]
        rows.append(
            " & ".join(
                (
                    label,
                    _interval(brier),
                    _interval(coverage, scale=100, digits=1),
                    _interval(valid, scale=100, digits=1),
                )
            )
            + r" \\"
        )
        plot.append(rf"\RoneLabel{{{index}}}{{{label}}}")
        for panel, values in (("Brier", brier), ("Coverage", coverage)):
            if values[0] is not None:
                point, low, high = values
                plot.append(rf"\Rone{panel}{{{index}}}{{{point}}}{{{low}}}{{{high}}}")

    baseline = summary["probability_baselines"]["uniform"]["brier"]
    rows.append(r"\midrule")
    rows.append(rf"Constant 0.5 & {baseline:.3f} & -- & -- \\")
    return "\n".join(
        [
            r"\newcommand{\RoneRows}{%",
            *rows,
            "}",
            r"\newcommand{\RonePoints}{%",
            *plot,
            "}",
            rf"\newcommand{{\RoneBaseline}}{{{baseline}}}",
            "",
        ]
    )


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    output.write_text(_render(json.loads(source.read_text(encoding="utf-8"))), encoding="utf-8")
