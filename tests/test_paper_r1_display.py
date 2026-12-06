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
    assert display.count(r"\RoneBrier{") == len(summary["models"])
    assert display.count(r"\RoneCoverage{") == sum(
        item["families"]["clinical_uncertainty"]["coverage"][0] is not None
        for item in summary["models"]
    )
    for item in summary["models"]:
        point, low, high = item["families"]["clinical_uncertainty"]["brier"]
        assert f"{item['label']} & {point:.3f} [{low:.3f}, {high:.3f}]" in display
    baseline = summary["probability_baselines"]["uniform"]["brier"]
    assert rf"\newcommand{{\RoneBaseline}}{{{baseline}}}" in display
