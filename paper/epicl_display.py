"""Render the committed EpICL replicate table as LaTeX."""

import re
import sys
from pathlib import Path

_HEADER = "| Model | Seed | 3 rows | 6 rows | 12 rows |"
_METRIC = re.compile(r"([+-]\d+\.\d+)% \(([+-]\d+\.\d+) pp\)")


def _parse_metric(value):
    match = _METRIC.fullmatch(value.replace("\N{MINUS SIGN}", "-"))
    if match is None:
        raise ValueError(f"Invalid EpICL replicate cell: {value!r}")
    return match.groups()


def _render(source):
    section = source.split("\n## Replicates\n", 1)[1].split("\n## ", 1)[0]
    lines = iter(section.splitlines())
    for line in lines:
        if line == _HEADER:
            break
    else:
        raise ValueError("Missing EpICL replicate table")
    next(lines)

    rows = []
    wis_by_context = [[], [], []]
    for line in lines:
        if not line:
            break
        model, seed, *metrics = (cell.strip() for cell in line.strip("|").split("|"))
        if model not in {"Small", "Large"} or not seed.isdecimal() or len(metrics) != 3:
            raise ValueError(f"Invalid EpICL replicate row: {line!r}")
        cells = [model, seed]
        for context, metric in enumerate(metrics):
            wis, coverage = _parse_metric(metric)
            wis_by_context[context].append(float(wis))
            cells.append(rf"\({wis}\%\) (\({coverage}\) pp)")
        rows.append(" & ".join(cells) + r" \\")
    if not rows:
        raise ValueError("Empty EpICL replicate table")
    ranges = []
    for name, values in zip(("Six", "Twelve"), wis_by_context[1:], strict=True):
        bounds = rf"\({min(values):+.1f}\%\) to \({max(values):+.1f}\%\)"
        ranges.append(rf"\newcommand{{\EpICL{name}WIS}}{{{bounds}}}")
    return "\n".join([*ranges, r"\newcommand{\EpICLTable}{%", *rows, "}", ""])


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    output.write_text(_render(source.read_text(encoding="utf-8")), encoding="utf-8")
