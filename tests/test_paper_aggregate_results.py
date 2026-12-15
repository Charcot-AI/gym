import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

PAPER = Path(__file__).resolve().parents[1] / "paper"
SCHEMA = Draft202012Validator(json.loads((PAPER / "aggregate-results.schema.json").read_text()))
AGGREGATES = runpy.run_path(str(PAPER / "aggregate_results.py"))


def _run(script, source, dest, *args):
    return subprocess.run(
        [sys.executable, str(PAPER / script), str(source), str(dest), *args],
        capture_output=True,
        text=True,
        check=True,
    )


@pytest.mark.parametrize(
    ("script", "source"),
    [
        ("r1_display.py", PAPER / "results/r1-v2/summary.json"),
        ("epicl_display.py", PAPER.parent / "docs/epicl-finetune.md"),
    ],
)
def test_synthetic_build_uses_aggregate_schema(script, source, tmp_path):
    aggregate, output, direct = (tmp_path / name for name in ("input.json", "out", "direct"))
    _run(script, source, aggregate, "--normalize")
    data = json.loads(aggregate.read_text())
    SCHEMA.validate(data)
    assert data["split"] == "synthetic"
    _run(script, aggregate, output, "--aggregate")
    _run(script, source, direct)
    assert output.read_bytes() == direct.read_bytes()


def test_pending_retrospective_has_no_source_rows(tmp_path):
    data = {"schema_version": 1, "split": "retrospective", "status": "pending", "rows": []}
    SCHEMA.validate(data)
    assert data["rows"] == []
    output = tmp_path / "out"
    _run("retrospective_display.py", output, "--export", tmp_path / "missing.json")
    assert "Pending retrospective results" in output.read_text()


def _released_example():
    return {
        "schema_version": 1,
        "split": "retrospective",
        "status": "available",
        "rows": [
            {
                "model": "Mock&example",
                "target": "Synthetic example",
                "population": "Practice population",
                "status": "complete",
                "metrics": {
                    "Brier": {"value": 0.1, "n": None, "interval": [0.05, 0.15]},
                    "90% interval coverage": {"value": 0.9, "n": None, "interval": None},
                },
            }
        ],
    }


def _render(data):
    return AGGREGATES["retrospective_display"](AGGREGATES["validate"](data))


def test_retrospective_accepts_same_schema_as_synthetic():
    data = _released_example()
    SCHEMA.validate(data)
    rendered = _render(data)
    assert (
        r"Mock\&example & Synthetic example / Practice population & Brier "
        r"& 0.100 [0.050, 0.150] & Not released" in rendered
    )
    assert r"\RetrospectiveCoverageRow{Mock\&example}{0.900000}" in rendered


def test_retrospective_escapes_math_in_labels():
    data = _released_example()
    data["rows"][0]["target"] = "HbA1c ≥ 7% (± 1%)"
    data["rows"][0]["population"] = "Age ≤ 65"
    heading = r"HbA1c \ensuremath{\geq} 7\% (\ensuremath{\pm} 1\%) / Age \ensuremath{\leq} 65"
    rendered = _render(data)
    assert f" & {heading} & " in rendered
    assert rf"\RetrospectiveCoveragePanel{{{heading}}}" in rendered


@pytest.mark.parametrize(
    ("count", "accepted"), [(100, True), (100.0, True), (100.5, False), (True, False)]
)
def test_metric_count_matches_json_schema(count, accepted):
    data = _released_example()
    data["schema_version"] = 1.0
    data["rows"][0]["metrics"]["Brier"]["n"] = count
    assert SCHEMA.is_valid(data) is accepted
    if accepted:
        assert "0.100 [0.050, 0.150] & 100 " in _render(data)
    else:
        with pytest.raises(ValueError, match="Invalid metric count"):
            _render(data)


@pytest.mark.parametrize("error", ["pending_rows", "patient_fields", "empty_available", "interval"])
def test_rejects_invalid_aggregates(error):
    data = _released_example()
    if error == "pending_rows":
        data["status"] = "pending"
    elif error == "patient_fields":
        data["rows"][0]["patient_id"] = "synthetic-id"
    elif error == "empty_available":
        data["rows"] = []
    else:
        data["rows"][0]["metrics"]["Brier"]["interval"] = [0.2, 0.1]
    if error != "interval":
        assert not SCHEMA.is_valid(data)
    with pytest.raises(ValueError):
        _render(data)
