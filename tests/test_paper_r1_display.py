import json
import subprocess
import sys
from pathlib import Path


def test_display_reads_committed_summary(tmp_path):
    paper = Path(__file__).resolve().parents[1] / "paper"
    source = paper / "results" / "r1" / "summary.json"
    output = tmp_path / "r1-display.tex"
    subprocess.run(
        [sys.executable, str(paper / "r1_display.py"), str(source), str(output)], check=True
    )

    summary = json.loads(source.read_text(encoding="utf-8"))
    lines = iter(output.read_text(encoding="utf-8").splitlines())
    models = sorted(summary["models"], key=lambda item: item["label"].casefold())
    for index, model in enumerate(models, start=2):
        clinical = model["families"]["clinical_uncertainty"]
        assert next(lines) == rf"\RoneModel{{{index}}}{{{model['label']}}}"
        point, low, high = clinical["brier"]
        assert next(lines) == rf"\RoneBrier{{{index}}}{{{point:.6f}}}{{{low:.6f}}}{{{high:.6f}}}"
        if clinical["coverage"][0] is None:
            assert next(lines) == rf"\RoneNoCoverage{{{index}}}"
        else:
            point, low, high = clinical["coverage"]
            assert (
                next(lines)
                == rf"\RoneCoverage{{{index}}}{{{point:.6f}}}{{{low:.6f}}}{{{high:.6f}}}"
            )
    assert list(lines) == []
