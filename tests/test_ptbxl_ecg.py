import importlib.util
import json
import sys
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

np = pytest.importorskip("numpy")
pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ptbxl_ecg", ROOT / "scripts" / "ptbxl_ecg.py")
assert spec is not None and spec.loader is not None
ptbxl_ecg = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ptbxl_ecg
spec.loader.exec_module(ptbxl_ecg)

DATA = json.loads(ptbxl_ecg.DATA.read_text(encoding="utf-8"))
STATEMENTS = {
    **{code: {"rhythm": "1.0", "diagnostic_class": ""} for code in ("SR", "AFIB", "AFLT")},
    **{code: {"rhythm": "", "diagnostic_class": "MI"} for code in ("IMI", "ASMI")},
    "3AVB": {"rhythm": "", "diagnostic_class": "CD"},
}


def _row(ecg_id: int, codes: dict[str, float], **fields: str) -> dict[str, str]:
    return {
        "ecg_id": str(ecg_id),
        "patient_id": str(float(ecg_id)),
        "scp_codes": str(codes),
        "validated_by_human": "True",
        "pacemaker": "",
        "infarction_stadium1": "",
        "baseline_drift": "",
        "static_noise": "",
        "burst_noise": "",
        "electrodes_problems": "",
        "filename_hr": f"records500/00000/{ecg_id:05d}_hr",
    } | fields


def _beats(rate: int) -> np.ndarray:
    signal = np.zeros((ptbxl_ecg.SAMPLES, 12))
    signal[:: round(60 * ptbxl_ecg.SAMPLE_RATE / rate)] = 1.0
    return signal


def test_candidates_keep_only_validated_clean_single_class_recordings() -> None:
    rows = [
        _row(1, {"AFLT": 100.0}),
        _row(2, {"AFLT": 100.0}, validated_by_human="False"),
        _row(3, {"AFLT": 100.0}, static_noise="alles"),
        _row(4, {"AFLT": 0.0, "AFIB": 0.0}),
        _row(5, {"IMI": 100.0, "SR": 0.0}, infarction_stadium1="Stadium I"),
        _row(6, {"IMI": 100.0, "SR": 0.0}, infarction_stadium1="Stadium III"),
        _row(7, {"IMI": 80.0, "SR": 0.0}, infarction_stadium1="Stadium I"),
        _row(8, {"IMI": 100.0, "ASMI": 100.0}, infarction_stadium1="Stadium I"),
        _row(9, {"3AVB": 100.0, "SR": 0.0}),
        _row(10, {"3AVB": 100.0}, pacemaker="ja, pacemaker"),
        _row(11, {"AFLT": 100.0}),
        _row(12, {"AFLT": 100.0}, patient_id="11.0"),
    ]
    found = ptbxl_ecg.candidates(rows, STATEMENTS, DATA, {rows[10]["filename_hr"]})
    assert [(scp, row["ecg_id"]) for scp, row in found] == [
        ("AFLT", "1"),
        ("IMI", "5"),
        ("3AVB", "9"),
    ]


def test_selection_applies_the_rate_rule_once_per_patient() -> None:
    rows = [
        _row(1, {"AFLT": 100.0}),
        _row(2, {"AFLT": 100.0}),
        _row(3, {"AFLT": 100.0}, patient_id="2.0"),
        _row(4, {"3AVB": 100.0}),
        _row(5, {"3AVB": 100.0}),
        _row(6, {"IMI": 100.0}),
    ]
    scps = ["AFLT", "AFLT", "AFLT", "3AVB", "3AVB", "IMI"]
    rates = dict(
        zip((row["filename_hr"] for row in rows), [149, 150, 180, 49, 50, None], strict=True)
    )
    selected = ptbxl_ecg.select(list(zip(scps, rows, strict=True)), rates, {}, DATA)
    assert [(item["image"], item["scp"], item["ecg_id"]) for item in selected] == [
        ("ecg-06", "3AVB", 4),
        ("ecg-07", "AFLT", 2),
    ]


@pytest.mark.parametrize(
    ("scp", "levels", "kept"),
    [
        ("IMI", {"III": 0.1, "aVF": 0.1, "II": 0.0}, True),
        ("IMI", {"III": 0.1, "aVF": 0.09, "II": 0.1}, False),
        ("IMI", {"III": 0.0, "aVF": 0.0, "II": 0.0, "V2": 0.3, "V3": 0.3}, False),
        ("ASMI", {"V1": 0.1, "V2": 0.25, "V3": 0.0, "V4": 0.0}, True),
        ("ASMI", {"V1": 0.0, "V2": 0.24, "V3": 0.24, "V4": 0.0}, False),
        ("ASMI", {"V1": 0.0, "V2": 0.0, "V3": 0.25, "V4": 0.1}, True),
        ("ASMI", None, False),
    ],
)
def test_infarction_needs_st_elevation_in_two_contiguous_territory_leads(
    scp: str, levels: dict[str, float] | None, kept: bool
) -> None:
    row = _row(1, {scp: 100.0})
    full = None if levels is None else dict.fromkeys(ptbxl_ecg.LEADS, 0.0) | levels
    selected = ptbxl_ecg.select(
        [(scp, row)], {row["filename_hr"]: 70}, {row["filename_hr"]: full}, DATA
    )
    assert bool(selected) is kept
    if kept:
        assert selected[0]["st_elevation_mv"].keys() <= full.keys()


def test_st_elevation_measures_the_j_point_against_the_qrs_onset() -> None:
    signal = np.full((ptbxl_ecg.SAMPLES, 12), 0.05)
    for start in range(400, ptbxl_ecg.SAMPLES - 400, 400):
        signal[start : start + 20] += np.linspace(0, 1, 20)[:, None]
        signal[start + 20 : start + 40] += np.linspace(1, 0, 20)[:, None]
        # Lead III stays 0.2 mV above its pre-QRS level for the ST segment.
        signal[start + 20 : start + 40, 2] += np.linspace(0, 0.2, 20)
        signal[start + 40 : start + 140, 2] += 0.2
    levels = ptbxl_ecg.st_elevation(signal)
    assert levels is not None
    assert levels["III"] == pytest.approx(0.2, abs=0.01)
    assert levels["II"] == pytest.approx(0.0, abs=0.01)
    assert ptbxl_ecg.st_elevation(np.zeros((ptbxl_ecg.SAMPLES, 12))) is None


@pytest.mark.parametrize("rate", [40, 75, 150, 200])
def test_ventricular_rate_counts_regular_beats(rate: int) -> None:
    measured = ptbxl_ecg.ventricular_rate(_beats(rate))
    assert measured is not None
    assert abs(measured - rate) <= 1


def test_ventricular_rate_rejects_inconsistent_estimates() -> None:
    signal = np.zeros((ptbxl_ecg.SAMPLES, 12))
    signal[[100, 300, 500, 700, 900, 4900]] = 1.0
    assert ptbxl_ecg.ventricular_rate(signal) is None


def test_render_is_deterministic_and_draws_only_the_signal() -> None:
    flat = ptbxl_ecg.render(np.zeros((ptbxl_ecg.SAMPLES, 12)))
    assert flat == ptbxl_ecg.render(np.zeros((ptbxl_ecg.SAMPLES, 12)))
    for lead in range(12):
        signal = np.zeros((ptbxl_ecg.SAMPLES, 12))
        signal[:, lead] = 1.0
        assert ptbxl_ecg.render(signal) != flat
    with Image.open(BytesIO(flat)) as image:
        assert image.size == (ptbxl_ecg.WIDTH, ptbxl_ecg.HEIGHT)
        assert not getattr(image, "text", {})
