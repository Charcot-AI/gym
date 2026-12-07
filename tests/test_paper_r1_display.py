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
    assert next(lines) == rf"\newcommand{{\RoneBottom}}{{{len(models) + 1.5}}}"
    assert next(lines) == r"\newcommand{\RonePlot}{%"
    rows = []
    for index, model in enumerate(models, start=2):
        label = model["id"].split("/", 1)[1]
        clinical = model["families"]["clinical_uncertainty"]["metrics"]
        pharma = model["families"]["pharma_uncertainty"]["metrics"]
        assert next(lines) == rf"\RoneModel{{{index}}}{{{label}}}"
        for name in ("Brier", "Coverage"):
            mean = clinical[name.lower()]["mean"]
            value = "" if mean is None else f"{mean:.6f}"
            assert next(lines) == rf"\Rone{name}{{{index}}}{{{value}}}"
        row = [label]
        for metric in (clinical["brier"], clinical["coverage"], pharma["coverage"]):
            row.append("--" if metric["mean"] is None else "{mean:.3f} ({n})".format(**metric))
        row.append("Partial" if model["partial_run"] else "Complete")
        rows.append(" & ".join(row) + r" \\")
    assert next(lines) == "}"
    assert next(lines) == r"\newcommand{\RoneTable}{%"
    assert [next(lines) for _ in models] == rows
    assert next(lines) == "}"
    assert list(lines) == []
