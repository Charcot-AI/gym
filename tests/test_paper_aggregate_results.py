import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

PAPER = Path(__file__).resolve().parents[1] / "paper"
SCHEMA = Draft202012Validator(json.loads((PAPER / "aggregate-results.schema.json").read_text()))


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
    source = PAPER / "results/retrospective.json"
    data = json.loads(source.read_text())
    SCHEMA.validate(data)
    assert data["rows"] == []
    output = tmp_path / "out"
    _run("aggregate_results.py", source, output)
    assert "TODO & TODO & TODO & TODO & TODO" in output.read_text()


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


def test_retrospective_accepts_same_schema_as_synthetic(tmp_path):
    data = _released_example()
    SCHEMA.validate(data)
    source, output = tmp_path / "example.json", tmp_path / "out"
    source.write_text(json.dumps(data))
    _run("aggregate_results.py", source, output)
    assert (
        r"Mock\&example & Synthetic example / Practice population & Brier "
        r"& 0.100 [0.050, 0.150] & --" in output.read_text()
    )
    assert r"\RetrospectiveCoverageRow{Mock\&example}{0.900000}" in output.read_text()


def test_retrospective_escapes_math_in_labels(tmp_path):
    data = _released_example()
    data["rows"][0]["target"] = "HbA1c ≥ 7% (± 1%)"
    data["rows"][0]["population"] = "Age ≤ 65"
    source, output = tmp_path / "example.json", tmp_path / "out"
    source.write_text(json.dumps(data))
    _run("aggregate_results.py", source, output)
    heading = r"HbA1c \ensuremath{\geq} 7\% (\ensuremath{\pm} 1\%) / Age \ensuremath{\leq} 65"
    rendered = output.read_text()
    assert f" & {heading} & " in rendered
    assert rf"\RetrospectiveCoveragePanel{{{heading}}}" in rendered


@pytest.mark.parametrize(
    ("count", "accepted"), [(100, True), (100.0, True), (100.5, False), (True, False)]
)
def test_metric_count_matches_json_schema(count, accepted, tmp_path):
    data = _released_example()
    data["schema_version"] = 1.0
    data["rows"][0]["metrics"]["Brier"]["n"] = count
    assert SCHEMA.is_valid(data) is accepted
    source, output = tmp_path / "example.json", tmp_path / "out"
    source.write_text(json.dumps(data))
    if accepted:
        _run("aggregate_results.py", source, output)
        assert "0.100 [0.050, 0.150] & 100 " in output.read_text()
    else:
        with pytest.raises(subprocess.CalledProcessError) as error:
            _run("aggregate_results.py", source, output)
        assert "Invalid metric count" in error.value.stderr


@pytest.mark.parametrize("error", ["pending_rows", "patient_fields", "empty_available", "interval"])
def test_rejects_invalid_aggregates(error, tmp_path):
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
    source = tmp_path / "invalid.json"
    source.write_text(json.dumps(data))
    with pytest.raises(subprocess.CalledProcessError, match="non-zero"):
        _run("aggregate_results.py", source, tmp_path / "out")
