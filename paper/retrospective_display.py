"""Render retrospective results from the approved public export only."""

import argparse
from pathlib import Path

from aggregate_results import AggregateResults, ResultRow, retrospective_display, validate
from uncertainty_export_contract import load_export


def _results(path: Path | None, approved_sha256: str | None) -> AggregateResults:
    pending: AggregateResults = {
        "schema_version": 1,
        "split": "retrospective",
        "status": "pending",
        "rows": [],
    }
    if path is None:
        return pending
    try:
        document = load_export(path, approved_sha256=approved_sha256)
    except FileNotFoundError as error:
        if error.filename == str(path):
            return pending
        raise
    rows: dict[tuple[str, str, str], ResultRow] = {}
    for cell in document["cells"]:
        model, target, population = (cell[name] for name in ("model", "target", "population"))
        row = rows.setdefault(
            (model, target, population),
            {
                "model": model,
                "target": target,
                "population": population,
                "status": "complete",
                "metrics": {},
            },
        )
        if cell["status"] != "ok":
            row["status"] = "partial"
        row["metrics"][cell["metric"]] = {
            "value": cell.get("estimate"),
            "n": cell.get("n"),
            "interval": cell.get("ci95"),
        }
    return (
        validate({**pending, "status": "available", "rows": list(rows.values())})
        if rows
        else pending
    )


def main() -> None:
    """Read the configured input, leaving the output unchanged when identical."""
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--approved-sha256")
    args = parser.parse_args()
    try:
        rendered = retrospective_display(_results(args.export, args.approved_sha256))
    except ValueError as error:
        parser.error(str(error))
    if not args.output.exists() or args.output.read_text(encoding="utf-8") != rendered:
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
