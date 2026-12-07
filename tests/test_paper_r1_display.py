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
    display = output.read_text(encoding="utf-8")
    lines = display.splitlines()
    models = sorted(summary["models"], key=lambda item: item["label"].casefold())
    for item, line in zip(models, lines[1:], strict=False):
        label, brier, coverage, _validity = line.split(" & ")
        clinical = item["families"]["clinical_uncertainty"]
        point, low, high = clinical["brier"]
        assert label == item["label"]
        assert brier == f"{point:.3f} [{low:.3f}, {high:.3f}]"
        if clinical["coverage"][0] is None:
            assert coverage == "--"
        else:
            point, low, high = (value * 100 for value in clinical["coverage"])
            assert coverage == f"{point:.1f} [{low:.1f}, {high:.1f}]"
    baseline = summary["probability_baselines"]["uniform"]["brier"]
    assert lines[len(models) + 2] == rf"Constant 0.5 & {baseline:.3f} & -- & -- \\"
