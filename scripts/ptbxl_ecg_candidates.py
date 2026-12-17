"""Prepare PTB-XL ECG candidates for asset review.

Selects recordings by their human-validated SCP statements, replots them like the
packaged acute care tracings, and writes a bundle whose reviews are pending.
The bundle is review material only: the asset loader rejects it until a privacy
reviewer and a distinct clinical reviewer approve every asset.
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import time
import urllib.request
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SOURCE = "https://physionet.org/files/ptb-xl/1.0.3/"
CONTENT = "https://physionet.org/content/ptb-xl/1.0.3/"
ICD10CM = "http://hl7.org/fhir/sid/icd-10-cm"
PACKAGED = Path(__file__).parents[1] / "src/charcot_gym/tasks/acute_care/images/attribution.json"
PER_CLASS = 2
QUALITY_FLAGS = ("baseline_drift", "static_noise", "burst_noise", "electrodes_problems")
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
LAYOUT = (("I", "aVR", "V1", "V4"), ("II", "aVL", "V2", "V5"), ("III", "aVF", "V3", "V6"))
BASELINES = (155, 330, 505, 695)
WIDTH, HEIGHT = 1290, 820
LEFT, TOP, RIGHT, BOTTOM = 15, 40, 1265, 785
PX_PER_MM = 5
PX_PER_SECOND = 25 * PX_PER_MM
PX_PER_MV = 10 * PX_PER_MM
SAMPLE_RATE = 500
SAMPLES = 5000


@dataclass(frozen=True)
class Target:
    """An SCP statement and the ICD-10-CM code proposed for clinical review."""

    scp: str
    kind: str
    code: str
    display: str


# Displays follow the ICD-10-CM tabular list (CDC/NCHS, FY 2025).
TARGETS = (
    Target("AFLT", "rhythm", "I48.92", "Unspecified atrial flutter"),
    Target("SVTAC", "rhythm", "I47.10", "Supraventricular tachycardia, unspecified"),
    Target("PSVT", "rhythm", "I47.19", "Other supraventricular tachycardia"),
    Target("STACH", "rhythm", "R00.0", "Tachycardia, unspecified"),
    Target("SBRAD", "rhythm", "R00.1", "Bradycardia, unspecified"),
    Target("PACE", "rhythm", "Z95.0", "Presence of cardiac pacemaker"),
    Target("2AVB", "conduction", "I44.1", "Atrioventricular block, second degree"),
    Target("1AVB", "conduction", "I44.0", "Atrioventricular block, first degree"),
    Target("WPW", "conduction", "I45.6", "Pre-excitation syndrome"),
    Target("CLBBB", "conduction", "I44.7", "Left bundle-branch block, unspecified"),
    Target("CRBBB", "conduction", "I45.10", "Unspecified right bundle-branch block"),
    Target("LNGQT", "conduction", "I45.81", "Long QT syndrome"),
    Target(
        "IMI",
        "infarction",
        "I21.19",
        "ST elevation (STEMI) myocardial infarction involving other coronary artery of "
        "inferior wall",
    ),
    Target(
        "ILMI",
        "infarction",
        "I21.19",
        "ST elevation (STEMI) myocardial infarction involving other coronary artery of "
        "inferior wall",
    ),
    Target(
        "ASMI",
        "infarction",
        "I21.09",
        "ST elevation (STEMI) myocardial infarction involving other coronary artery of "
        "anterior wall",
    ),
    Target(
        "ALMI",
        "infarction",
        "I21.09",
        "ST elevation (STEMI) myocardial infarction involving other coronary artery of "
        "anterior wall",
    ),
    Target("INJAS", "injury", "I21.4", "Non-ST elevation (NSTEMI) myocardial infarction"),
    Target("INJAL", "injury", "I21.4", "Non-ST elevation (NSTEMI) myocardial infarction"),
    Target("INJIN", "injury", "I21.4", "Non-ST elevation (NSTEMI) myocardial infarction"),
    Target("ISCAL", "ischemia", "I24.9", "Acute ischemic heart disease, unspecified"),
    Target("ISCAS", "ischemia", "I24.9", "Acute ischemic heart disease, unspecified"),
    Target("ISCIN", "ischemia", "I24.9", "Acute ischemic heart disease, unspecified"),
    Target("ISCIL", "ischemia", "I24.9", "Acute ischemic heart disease, unspecified"),
    Target("ISCLA", "ischemia", "I24.9", "Acute ischemic heart disease, unspecified"),
)


def _matches(row: dict[str, str], codes: dict[str, float], target: Target) -> bool:
    others = {item.scp for item in TARGETS} - {target.scp}
    if target.scp not in codes or others & codes.keys():
        return False
    if target.kind == "rhythm":
        return True
    if codes[target.scp] != 100:
        return False
    # Only the acute stage shows the injury pattern the proposed code describes.
    return target.kind != "infarction" or row["infarction_stadium1"] == "Stadium I"


def select(rows: list[dict[str, str]], excluded: set[str]) -> list[tuple[Target, dict[str, str]]]:
    """Pick the least ambiguous validated recordings, one patient at most once."""
    patients = {row["patient_id"] for row in rows if row["filename_hr"] in excluded}
    selected = []
    for target in TARGETS:
        matches = []
        for row in rows:
            if row["validated_by_human"] != "True" or any(
                row[flag].strip() for flag in QUALITY_FLAGS
            ):
                continue
            codes = ast.literal_eval(row["scp_codes"])
            if _matches(row, codes, target):
                matches.append((len(codes), int(row["ecg_id"]), row))
        taken = 0
        for _, _, row in sorted(matches, key=lambda item: item[:2]):
            if taken == PER_CLASS:
                break
            if row["patient_id"] not in patients:
                patients.add(row["patient_id"])
                selected.append((target, row))
                taken += 1
    return selected


def render(signal: np.ndarray) -> bytes:
    """Replot 10 s of 12-lead signal in mV at 25 mm/s and 10 mm/mV."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100)
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set_xlim(0, WIDTH)
    axes.set_ylim(HEIGHT, 0)
    axes.axis("off")
    for step, color, width in ((PX_PER_MM, "#fbe6e6", 0.6), (5 * PX_PER_MM, "#eba3a3", 0.8)):
        axes.vlines(np.arange(LEFT, RIGHT + 1, step) - 0.5, TOP, BOTTOM + 1, color, lw=width)
        axes.hlines(np.arange(TOP, BOTTOM + 1, step) - 0.5, LEFT, RIGHT + 1, color, lw=width)
    axes.text(15, 21, "12-lead ECG     |     25 mm/s     |     10 mm/mV", fontsize=10, va="center")
    x = LEFT + np.arange(SAMPLES) * PX_PER_SECOND / SAMPLE_RATE
    quarter = SAMPLES // 4
    for baseline, leads in zip(BASELINES, LAYOUT, strict=False):
        for column, lead in enumerate(leads):
            window = slice(column * quarter, (column + 1) * quarter)
            trace = baseline - signal[window, LEADS.index(lead)] * PX_PER_MV
            axes.plot(x[window], trace, color="black", lw=1.0)
            axes.text(x[window][0] + 7, baseline - 64, lead, fontsize=11, va="center")
    axes.plot(x, BASELINES[3] - signal[:, 1] * PX_PER_MV, color="black", lw=1.0)
    axes.text(LEFT + 7, BASELINES[3] - 64, "II", fontsize=11, va="center")
    pulse = BOTTOM + 25
    axes.plot(
        np.array([15, 25, 25, 50, 50, 60]) - 0.5,
        np.array([pulse, pulse, pulse - PX_PER_MV, pulse - PX_PER_MV, pulse, pulse]) - 0.5,
        color="black",
        lw=1.0,
    )
    axes.text(71, pulse - 6, "1 mV", fontsize=11, va="center")
    canvas.draw()
    rgb = Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba()).convert("RGB")
    output = io.BytesIO()
    rgb.quantize(64, dither=Image.Dither.NONE).save(output, format="PNG", optimize=True)
    return output.getvalue()


def _fetch(cache: Path, name: str, checksums: dict[str, str] | None = None) -> bytes:
    path = cache / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            try:
                with urllib.request.urlopen(SOURCE + name, timeout=120) as response:
                    path.write_bytes(response.read())
                break
            except OSError:
                # PhysioNet answers the occasional request with a gateway error.
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
    data = path.read_bytes()
    if checksums is not None and sha256(data).hexdigest() != checksums[name]:
        raise ValueError(f"{name} does not match the PTB-XL checksum")
    return data


def _signal(cache: Path, record: str, checksums: dict[str, str]) -> np.ndarray:
    header = _fetch(cache, f"{record}.hea", checksums).decode().splitlines()
    if header[0].split()[1:4] != ["12", "500", "5000"]:
        raise ValueError(f"{record} is not a 10 s, 500 Hz, 12-lead record")
    fields = [line.split() for line in header[1:13]]
    names = tuple(line[-1].upper() for line in fields)
    if names != tuple(lead.upper() for lead in LEADS) or {line[1] for line in fields} != {"16"}:
        raise ValueError(f"{record} has an unexpected signal layout")
    gains = np.array([float(line[2].split("(")[0]) for line in fields])
    raw = np.frombuffer(_fetch(cache, f"{record}.dat", checksums), dtype="<i2")
    return raw.reshape(SAMPLES, 12) / gains


def build(cache: Path, out: Path) -> list[dict[str, Any]]:
    """Write the pending bundle, its attribution and the reviewer sheet."""
    checksums = {
        name: digest
        for digest, name in (
            line.split() for line in _fetch(cache, "SHA256SUMS.txt").decode().splitlines()
        )
    }
    database = _fetch(cache, "ptbxl_database.csv", checksums).decode()
    rows = list(csv.DictReader(io.StringIO(database)))
    packaged = json.loads(PACKAGED.read_text(encoding="utf-8"))
    excluded = {
        url.removeprefix(CONTENT).removesuffix(".dat") for url in packaged["files"].values()
    }
    pending = {"status": "pending", "reviewer": None, "at": None}
    assets, sheet, files = [], [], {}
    (out / "pages").mkdir(parents=True)
    for index, (target, row) in enumerate(select(rows, excluded), start=1):
        record = row["filename_hr"]
        png = render(_signal(cache, record, checksums))
        page = f"pages/ptbxl-{int(row['ecg_id']):05d}.png"
        (out / page).write_bytes(png)
        asset_id = sha256(f"ptb-xl-1.0.3:{row['ecg_id']}".encode()).hexdigest()[:16]
        digest = sha256(png).hexdigest()
        diagnosis = {"system": ICD10CM, "code": target.code, "display": target.display}
        assets.append(
            {
                "asset_id": asset_id,
                "group_id": f"ptbxl-patient-{int(float(row['patient_id'])):05d}",
                "category": "ecg_tracing",
                "pages": [{"file": page, "sha256": digest, "width": WIDTH, "height": HEIGHT}],
                "date_offset_applied": True,
                # Synthetic timestamp: no source recording date enters the bundle.
                "facts": {"recorded_at": f"2027-03-01T08:{index:02d}:00Z", "diagnosis": diagnosis},
                "identity_slots": [],
                "privacy_review": pending,
                "clinical_review": pending,
            }
        )
        files[page] = f"{CONTENT}{record}.dat"
        sheet.append(
            {
                "asset_id": asset_id,
                "file": page,
                "sha256": digest,
                "ptbxl_ecg_id": row["ecg_id"],
                "ptbxl_record": record,
                "selected_scp": target.scp,
                "class": target.kind,
                "scp_codes": row["scp_codes"],
                "infarction_stadium1": row["infarction_stadium1"],
                "proposed_icd10cm": target.code,
                "proposed_display": target.display,
                "privacy_review": "pending",
                "clinical_review": "pending",
            }
        )
    manifest = json.dumps({"version": 1, "assets": assets}, indent=2) + "\n"
    (out / "manifest.json").write_text(manifest, encoding="utf-8")
    attribution = {**packaged, "files": files}
    (out / "attribution.json").write_text(
        json.dumps(attribution, indent=2) + "\n", encoding="utf-8"
    )
    with (out / "review-sheet.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sheet[0]))
        writer.writeheader()
        writer.writerows(sheet)
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="PTB-XL download cache")
    parser.add_argument("--out", type=Path, required=True, help="new bundle directory")
    args = parser.parse_args()
    sheet = build(args.cache, args.out)
    print(f"{len(sheet)} pending ECG assets written to {args.out}")


if __name__ == "__main__":
    main()
