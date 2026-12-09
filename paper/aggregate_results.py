"""Validate and render aggregate-only paper inputs."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Literal, TypedDict


class Estimate(TypedDict):
    """An aggregate estimate and its optional count and interval."""

    value: float | None
    n: int | None
    interval: list[float] | None


class ResultRow(TypedDict):
    """Metrics for one model, target, and population."""

    model: str
    target: str
    population: str
    status: Literal["complete", "partial"]
    metrics: dict[str, Estimate]


class AggregateResults(TypedDict):
    """The versioned document shared by both evaluation splits."""

    schema_version: Literal[1]
    split: Literal["synthetic", "retrospective"]
    status: Literal["available", "pending"]
    rows: list[ResultRow]


def _fields(item, fields):
    if not isinstance(item, dict) or item.keys() != set(fields.split()):
        raise ValueError(f"Expected exactly these fields: {fields}")


def _label(value):
    return isinstance(value, str) and bool(value.strip()) and value.isprintable()


def _number(value):
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def _whole_number(value):
    return type(value) is int or (type(value) is float and value.is_integer())


def validate(data) -> AggregateResults:
    """Check document shape and constraints and normalize integer fields."""
    _fields(data, "schema_version split status rows")
    split, status, rows = data["split"], data["status"], data["rows"]
    if not _whole_number(data["schema_version"]) or data["schema_version"] != 1:
        raise ValueError("Unsupported aggregate schema version")
    data["schema_version"] = 1
    if split not in ("synthetic", "retrospective") or status not in ("available", "pending"):
        raise ValueError("Invalid aggregate split or status")
    if not isinstance(rows, list) or bool(rows) != (status == "available"):
        raise ValueError("Available results require rows; pending results must have no rows")
    keys = set()
    for row in rows:
        _fields(row, "model target population status metrics")
        key = (row["model"], row["target"], row["population"])
        if not all(map(_label, key)) or row["status"] not in ("complete", "partial"):
            raise ValueError("Invalid result row labels or status")
        if key in keys:
            raise ValueError("Duplicate model, target and population")
        keys.add(key)
        if not isinstance(row["metrics"], dict) or not row["metrics"]:
            raise ValueError("Each row requires one or more metrics")
        for name, metric in row["metrics"].items():
            _fields(metric, "value n interval")
            value, n, interval = metric["value"], metric["n"], metric["interval"]
            if not _label(name) or (value is not None and not _number(value)):
                raise ValueError("Invalid metric name or estimate")
            if n is not None:
                if not _whole_number(n) or n < (0 if value is None else 1):
                    raise ValueError("Invalid metric count")
                metric["n"] = int(n)
            if interval is not None and (
                value is None
                or not isinstance(interval, list)
                or len(interval) != 2
                or not all(map(_number, interval))
                or interval[0] > interval[1]
            ):
                raise ValueError("Invalid metric interval")
    return data


def synthetic(rows: list[ResultRow]) -> AggregateResults:
    """Build a validated document from synthetic result rows."""
    return validate(dict(schema_version=1, split="synthetic", status="available", rows=rows))


def load(path: Path) -> AggregateResults:
    """Read and validate an aggregate JSON document."""
    return validate(json.loads(path.read_text(encoding="utf-8")))


def save(path: Path, data: AggregateResults) -> None:
    """Write a validated aggregate JSON document."""
    path.write_text(json.dumps(validate(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")


_ESCAPES = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "$": r"\$",
        "&": r"\&",
        "#": r"\#",
        "%": r"\%",
        "_": r"\_",
        "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
        "≥": r"\ensuremath{\geq}",
        "≤": r"\ensuremath{\leq}",
        "±": r"\ensuremath{\pm}",
        "∓": r"\ensuremath{\mp}",
        "≠": r"\ensuremath{\neq}",
        "≈": r"\ensuremath{\approx}",
        "\N{MULTIPLICATION SIGN}": r"\ensuremath{\times}",
        "÷": r"\ensuremath{\div}",
        "\N{MINUS SIGN}": r"\ensuremath{-}",
        "∞": r"\ensuremath{\infty}",
    }
)


def tex(label: str) -> str:
    """Escape a data label for LaTeX."""
    return label.translate(_ESCAPES)


def _model_label(row: ResultRow) -> str:
    model = row["model"]
    return f"{model} (partial)" if row["status"] == "partial" else model


def _retrospective_coverage(data: AggregateResults) -> list[str]:
    if data["status"] == "pending":
        return ["TODO"]
    groups = defaultdict(list)
    for row in data["rows"]:
        metric = row["metrics"].get("90% interval coverage")
        if metric is not None and metric["value"] is not None:
            value = metric["value"]
            if not 0 <= value <= 1:
                raise ValueError("90% interval coverage must be a proportion")
            groups[row["target"], row["population"]].append((_model_label(row), value))
    lines = []
    for (target, population), models in sorted(groups.items()):
        models.sort()
        for start in range(0, len(models), 10):
            heading = tex(f"{target} / {population}")
            lines.append(rf"\RetrospectiveCoveragePanel{{{heading}}}{{%")
            for model, value in models[start : start + 10]:
                lines.append(rf"\RetrospectiveCoverageRow{{{tex(model)}}}{{{value:.6f}}}")
            lines.append("}")
    return lines or ["No 90\\% interval coverage estimates were released."]


def retrospective_display(data: AggregateResults) -> str:
    """Render the retrospective table and coverage panels."""
    if data["split"] != "retrospective":
        raise ValueError("Expected retrospective results")
    lines = [r"\newcommand{\RetrospectiveTable}{%"]
    if data["status"] == "pending":
        lines.append(r"TODO & TODO & TODO & TODO & TODO \\")
    for row in data["rows"]:
        for name, metric in row["metrics"].items():
            value, n, interval = metric["value"], metric["n"], metric["interval"]
            estimate = "--" if value is None else f"{value:.3f}"
            if interval is not None:
                estimate += f" [{interval[0]:.3f}, {interval[1]:.3f}]"
            cells = [
                tex(_model_label(row)),
                tex(f"{row['target']} / {row['population']}"),
                tex(name),
                estimate,
                "--" if n is None else str(n),
            ]
            lines.append(" & ".join(cells) + r" \\")
    return "\n".join(
        [
            *lines,
            "}",
            r"\newcommand{\RetrospectiveCoverage}{%",
            *_retrospective_coverage(data),
            "}",
            "",
        ]
    )


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    output.write_text(retrospective_display(load(source)), encoding="utf-8")
