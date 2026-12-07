"""Render the archived R1-v2 summary as LaTeX figure and table data."""

import json
import sys
from pathlib import Path

_TEX_ESCAPES = dict(
    zip(
        "\\{}$&#%_^~",
        (
            r"\textbackslash{}",
            r"\{",
            r"\}",
            r"\$",
            r"\&",
            r"\#",
            r"\%",
            r"\_",
            r"\textasciicircum{}",
            r"\textasciitilde{}",
        ),
        strict=True,
    )
)


def _label(model):
    return model["id"].split("/", 1)[-1].translate(str.maketrans(_TEX_ESCAPES))


def _render(summary):
    models = sorted(summary["models"], key=_label)
    plot = []
    table = []
    for index, model in enumerate(models, start=2):
        label = _label(model)
        clinical = model["families"]["clinical_uncertainty"]["metrics"]
        pharma = model["families"]["pharma_uncertainty"]["metrics"]
        plot.append(rf"\RoneModel{{{index}}}{{{label}}}")
        for macro, metric in (
            ("RoneBrier", clinical["brier"]),
            ("RoneCoverage", clinical["coverage"]),
        ):
            mean = metric["mean"]
            value = "" if mean is None else f"{mean:.6f}"
            plot.append(rf"\{macro}{{{index}}}{{{value}}}")
        cells = [label]
        for metric in (clinical["brier"], clinical["coverage"], pharma["coverage"]):
            mean = metric["mean"]
            cells.append("--" if mean is None else f"{mean:.3f} ({metric['n']})")
        cells.append("Partial" if model["partial_run"] else "Complete")
        table.append(" & ".join(cells) + r" \\")
    return "\n".join(
        [
            rf"\newcommand{{\RoneBottom}}{{{len(models) + 1.5}}}",
            r"\newcommand{\RonePlot}{%",
            *plot,
            "}",
            r"\newcommand{\RoneTable}{%",
            *table,
            "}",
            "",
        ]
    )


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    output.write_text(_render(json.loads(source.read_text(encoding="utf-8"))), encoding="utf-8")
