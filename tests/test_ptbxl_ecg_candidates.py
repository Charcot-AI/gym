from __future__ import annotations

import importlib
import io
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).parents[1]


@pytest.fixture
def candidates(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    yield importlib.import_module("ptbxl_ecg_candidates")
    sys.modules.pop("ptbxl_ecg_candidates", None)


def _row(ecg_id: int, patient: int, codes: dict[str, float], **fields: str) -> dict[str, str]:
    row = {
        "ecg_id": str(ecg_id),
        "patient_id": f"{patient}.0",
        "scp_codes": str(codes),
        "validated_by_human": "True",
        "infarction_stadium1": "",
        "filename_hr": f"records500/00000/{ecg_id:05d}_hr",
        "baseline_drift": "",
        "static_noise": "",
        "burst_noise": "",
        "electrodes_problems": "",
    }
    return row | fields


def test_selection_uses_only_validated_unambiguous_recordings(candidates: Any) -> None:
    rows = [
        _row(1, 1, {"AFLT": 0.0}, validated_by_human="False"),
        _row(2, 2, {"AFLT": 0.0}, static_noise="I"),
        _row(3, 3, {"AFLT": 0.0, "ABQRS": 0.0}),
        _row(4, 4, {"AFLT": 0.0}),
        _row(5, 4, {"STACH": 0.0}),
        _row(6, 5, {"AFLT": 0.0, "STACH": 0.0}),
        _row(7, 6, {"IMI": 100.0}),
        _row(8, 7, {"IMI": 100.0}, infarction_stadium1="Stadium I"),
        _row(9, 8, {"ISCAL": 50.0}),
        _row(10, 9, {"CLBBB": 100.0}),
        _row(11, 9, {"CRBBB": 100.0}),
    ]

    selected = candidates.select(rows, {"records500/00000/00010_hr"})

    assert [(target.scp, row["ecg_id"]) for target, row in selected] == [
        ("AFLT", "4"),
        ("AFLT", "3"),
        ("IMI", "8"),
    ]


def test_render_matches_the_packaged_page_geometry(candidates: Any) -> None:
    pytest.importorskip("matplotlib")
    time = np.arange(candidates.SAMPLES) / candidates.SAMPLE_RATE
    signal = np.tile(0.5 * np.sin(2 * np.pi * time)[:, None], (1, 12))

    png = candidates.render(signal)

    image = Image.open(io.BytesIO(png))
    packaged = Image.open(ROOT / "src/charcot_gym/tasks/acute_care/images/ecg-01.png")
    assert (image.size, image.mode, image.info) == (packaged.size, packaged.mode, {})
    assert png == candidates.render(signal)
