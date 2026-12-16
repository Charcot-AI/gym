import subprocess
import sys
from pathlib import Path


def test_display_reads_committed_epicl_replicates(tmp_path):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "epicl-display.tex"
    subprocess.run(
        [
            sys.executable,
            str(root / "paper/epicl_display.py"),
            str(root / "docs/epicl-finetune.md"),
            str(output),
        ],
        check=True,
    )

    table, plot = output.read_text(encoding="utf-8").split(r"\newcommand{\EpICLPlot}{%")
    three, six, twelve, header, *rows, footer = table.splitlines()
    assert three == r"\newcommand{\EpICLThreeWIS}{\(-13.1\%\) to \(-9.9\%\)}"
    assert six == r"\newcommand{\EpICLSixWIS}{\(-23.1\%\) to \(-17.7\%\)}"
    assert twelve == r"\newcommand{\EpICLTwelveWIS}{\(-14.4\%\) to \(-13.0\%\)}"
    assert header == r"\newcommand{\EpICLTable}{%"
    assert footer == "}"
    assert [row.split(" & ")[:2] for row in rows] == [
        ["Small", "1"],
        ["Small", "2"],
        ["Small", "3"],
        ["Small", "4"],
        ["Large", "1"],
        ["Large", "2"],
        ["Large", "3"],
    ]
    assert rows[0] == (
        r"Small & 1 & \(-9.9\%\) (\(-0.9\) pp) & \(-22.3\%\) (\(+8.0\) pp)"
        r" & \(-13.8\%\) (\(+3.3\) pp) \\"
    )
    assert rows[-1] == (
        r"Large & 3 & {\boldmath \(-13.1\%\)} (\(+2.8\) pp) & \(-19.0\%\) (\(+6.4\) pp)"
        r" & {\boldmath \(-14.4\%\)} (\(+2.5\) pp) \\"
    )
    assert r"{\boldmath \(-23.1\%\)}" in rows[1]
    points = plot.strip().splitlines()
    assert len(points) == 22
    assert len(set(points[:-1])) == 21
    assert points[-1] == "}"
    assert r"\EpICLPoint{6}{2}{-23.1}" in points
    assert r"\EpICLPoint{12}{7}{-14.4}" in points
