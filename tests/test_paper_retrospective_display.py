import json
import subprocess
import sys
from pathlib import Path

import pytest

PAPER = Path(__file__).resolve().parents[1] / "paper"
FIXTURE = PAPER / "results/synthetic-retrospective-export.json"
APPROVED_SHA256 = "e642edf9d94a847e2e315afc97d56c0990501cd77400a5110fc2c5eff0a5a331"


def _run(source, output, digest=APPROVED_SHA256):
    command = [sys.executable, str(PAPER / "retrospective_display.py"), str(output)]
    if source is not None:
        command.extend(["--export", str(source)])
    if digest is not None:
        command.extend(["--approved-sha256", digest])
    return subprocess.run(command, capture_output=True, text=True, check=False)


def test_renders_public_estimates_and_preserves_missing_cells(tmp_path):
    output = tmp_path / "output.tex"
    result = _run(FIXTURE, output)
    assert result.returncode == 0, result.stderr
    rendered = output.read_text()
    assert "External weighting & Weighted interval score & 0.125 [not released] & 25" in rendered
    assert r"90\% interval coverage & 0.875 [0.750, 0.950] & Not released" in rendered
    assert r"\RetrospectiveCoverageRow{Synthetic example}{0.875000}" in rendered
    assert (
        "Mock event / Practice population & Brier score & Not available & Not released" in rendered
    )
    assert (
        "Mock event / External weighting & Brier score & Not available & Not released" in rendered
    )


def test_removing_export_replaces_populated_output_with_todos(tmp_path):
    output = tmp_path / "output.tex"
    assert _run(FIXTURE, output).returncode == 0
    assert _run(None, output, None).returncode == 0
    rendered = output.read_text()
    assert "Pending retrospective results" in rendered
    assert "No retrospective coverage estimates available." in rendered
    assert "Synthetic example" not in rendered


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("tampered", "hash does not match its payload"),
        ("missing_approval", "hash does not match the approval record"),
        ("restricted", "Invalid public retrospective export schema"),
        ("generic", "Invalid public retrospective export schema"),
        ("small_cell", "Invalid public retrospective export schema"),
    ],
)
def test_rejects_unapproved_and_unsafe_inputs(tmp_path, case, error):
    data = json.loads(FIXTURE.read_text())
    if case == "tampered":
        data["cells"][0]["estimate"] = 0.3
    elif case == "restricted":
        data = {"schema": "real-uncertainty-population-v1", "checkpoint_revisions": {}, "cells": []}
    elif case == "generic":
        data = {"schema_version": 1, "split": "retrospective", "status": "available", "rows": []}
    elif case == "small_cell":
        data["cells"][0]["n"] = 9
    source, output = tmp_path / "input.json", tmp_path / "output.tex"
    source.write_text(json.dumps(data))
    result = _run(source, output, None if case == "missing_approval" else APPROVED_SHA256)
    assert result.returncode != 0
    assert error in result.stderr
    assert not output.exists()
