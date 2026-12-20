import json
import subprocess
import sys
from pathlib import Path


def test_display_reads_committed_summary(tmp_path):
    paper = Path(__file__).resolve().parents[1] / "paper"
    source = paper / "results" / "r1-v2" / "summary.json"
    output = tmp_path / "r1-display.tex"
    subprocess.run(
        [sys.executable, str(paper / "r1_display.py"), str(source), str(output)], check=True
    )

    summary = json.loads(source.read_text(encoding="utf-8"))
    lines = iter(output.read_text(encoding="utf-8").splitlines())
    models = sorted(summary["models"], key=lambda item: item["id"].split("/", 1)[1])
    assert next(lines) == r"\newcommand{\RoneTable}{%"
    rows = []
    for model in models:
        label = model["id"].split("/", 1)[1]
        clinical = model["families"]["clinical_uncertainty"]["metrics"]
        pharma = model["families"]["pharma_uncertainty"]["metrics"]
        row = [label]
        for metric in (clinical["brier"], clinical["coverage"], pharma["coverage"]):
            row.append("None" if metric["mean"] is None else "{mean:.3f} ({n})".format(**metric))
        row.append("Partial" if model["partial_run"] else "Complete")
        rows.append(" & ".join(row) + r" \\")
    assert [next(lines) for _ in models] == rows
    assert next(lines) == "}"
    assert list(lines) == []
