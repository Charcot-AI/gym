"""Render the archived clinical summary as LaTeX plot coordinates."""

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


def _render(summary):
    models = sorted(summary["models"], key=lambda model: model["label"].casefold())
    rows = []
    for index, model in enumerate(models, start=2):
        label = model["label"].translate(str.maketrans(_TEX_ESCAPES))
        clinical = model["families"]["clinical_uncertainty"]
        point, low, high = clinical["brier"]
        rows.append(rf"\RoneModel{{{index}}}{{{label}}}")
        rows.append(rf"\RoneBrier{{{index}}}{{{point:.6f}}}{{{low:.6f}}}{{{high:.6f}}}")
        point, low, high = clinical["coverage"]
        if point is None:
            rows.append(rf"\RoneNoCoverage{{{index}}}")
        else:
            rows.append(rf"\RoneCoverage{{{index}}}{{{point:.6f}}}{{{low:.6f}}}{{{high:.6f}}}")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    output.write_text(_render(json.loads(source.read_text(encoding="utf-8"))), encoding="utf-8")
