"""Select and replot the PTB-XL recordings behind the public acute care tasks.

Recordings are chosen by their human-validated SCP statements and by the ventricular
rate and ST elevation measured from the signal, following the selection and rules declared in
src/charcot_gym/data/families/acute_care.json. The images carry no source demographics
or report text: the plot draws only the signal, lead names and the calibration.
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SOURCE = "https://physionet.org/files/ptb-xl/1.0.3/"
CONTENT = "https://physionet.org/content/ptb-xl/1.0.3/"
PACKAGE = Path(__file__).parents[1] / "src/charcot_gym"
DATA = PACKAGE / "data/families/acute_care.json"
IMAGES = PACKAGE / "tasks/acute_care/images"
# The first five tracings predate this script and stay byte-identical.
FIRST_IMAGE = 6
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
RATE_TOLERANCE = 0.1


def candidates(
    rows: list[dict[str, str]],
    statements: dict[str, dict[str, str]],
    data: dict[str, Any],
    excluded: set[str],
) -> list[tuple[str, dict[str, str]]]:
    """Return recordings whose validated statements name exactly one declared class."""
    selection = data["selection"]
    classes = {item["scp"]: item for item in data["classes"]}
    rhythms = {code for code, row in statements.items() if row["rhythm"]}
    infarctions = {code for code, row in statements.items() if row["diagnostic_class"] == "MI"}
    blocks = {code for code, item in classes.items() if item["kind"] == "conduction"}
    sinus = set(selection["rhythm_statements_allowed_with_infarction"])
    skipped = {row["patient_id"] for row in rows if row["filename_hr"] in excluded}
    found = []
    for row in rows:
        if (
            row["validated_by_human"] != "True"
            or row["patient_id"] in skipped
            or row["pacemaker"].strip()
            or any(row[flag].strip() for flag in selection["empty_quality_flags"])
        ):
            continue
        codes = ast.literal_eval(row["scp_codes"])
        acute = row["infarction_stadium1"] == selection["infarction_stage"]
        rhythm = codes.keys() & rhythms
        block = [code for code in blocks if codes.get(code) == 100]
        infarction = codes.keys() & infarctions
        if len(block) == 1 and not acute and rhythm <= sinus:
            scp = block[0]
        elif len(rhythm) == 1 and not block and not acute:
            (scp,) = rhythm
        elif (
            acute
            and len(infarction) == 1
            and not block
            and rhythm <= sinus
            and codes[next(iter(infarction))] == selection["infarction_likelihood"]
        ):
            (scp,) = infarction
        else:
            continue
        if scp in classes:
            found.append((scp, row))
    return found


def _beats(signal: np.ndarray) -> list[int]:
    slope = np.abs(np.diff(signal, axis=0)).sum(axis=1)
    envelope = np.convolve(slope, np.ones(40) / 40, mode="same")
    above = envelope > 0.5 * np.percentile(envelope, 98)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], above.astype(np.int8), [0]))))
    beats: list[int] = []
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        peak = int(start + np.argmax(envelope[start:stop]))
        # 200 ms is shorter than any conducted RR interval.
        if not beats or peak - beats[-1] > SAMPLE_RATE // 5:
            beats.append(peak)
    return beats


def ventricular_rate(signal: np.ndarray) -> int | None:
    """Measure beats per minute from QRS slopes, or None when two estimates disagree."""
    beats = _beats(signal)
    if len(beats) < 3:
        return None
    intervals = np.diff(beats)
    mean = 60 * SAMPLE_RATE / float(intervals.mean())
    median = 60 * SAMPLE_RATE / float(np.median(intervals))
    if abs(mean - median) > RATE_TOLERANCE * mean:
        return None
    return round(mean)


def st_elevation(signal: np.ndarray) -> dict[str, float] | None:
    """Measure the J-point level of the median beat in mV against the QRS onset, per lead."""
    before, after, quiet = 3 * SAMPLE_RATE // 10, SAMPLE_RATE // 2, SAMPLE_RATE // 50
    beats = [beat for beat in _beats(signal) if before <= beat <= len(signal) - after]
    if len(beats) < 3:
        return None
    # The median across beats removes ectopy and baseline wander without filtering the ST segment.
    beat = np.median([signal[peak - before : peak + after] for peak in beats], axis=0)
    slope = np.convolve(np.abs(np.diff(beat, axis=0)).sum(axis=1), np.ones(5) / 5, mode="same")
    search = slice(before - SAMPLE_RATE // 10, before + SAMPLE_RATE // 10)
    onset = offset = search.start + int(np.argmax(slope[search]))
    threshold = 0.1 * slope[search].max()
    # The QRS ends where all leads stay flat for 20 ms.
    while onset > quiet and slope[onset - quiet : onset].max() >= threshold:
        onset -= 1
    while offset < len(slope) - quiet and slope[offset : offset + quiet].max() >= threshold:
        offset += 1
    if onset == quiet or offset == len(slope) - quiet:
        return None
    level = beat[offset : offset + quiet // 2].mean(axis=0) - beat[onset - quiet : onset].mean(
        axis=0
    )
    return dict(zip(LEADS, (round(float(value), 3) for value in level), strict=True))


def _eligible(
    item: dict[str, Any], data: dict[str, Any], rate: int | None, levels: dict[str, float] | None
) -> bool:
    if rate is None:
        return False
    bounds = data["rules"][item["rule"]].get("ventricular_rate", {})
    if rate >= bounds.get("below", 10**6) or rate < bounds.get("at_least", 0):
        return False
    leads = item.get("contiguous_leads")
    if leads is None:
        return True
    if levels is None:
        return False
    criterion = data["selection"]["st_elevation"]
    elevated = [
        levels[lead] >= criterion["minimum_mv_by_lead"].get(lead, criterion["minimum_mv"])
        for lead in leads
    ]
    return any(first and second for first, second in pairwise(elevated))


def select(
    found: list[tuple[str, dict[str, str]]],
    rates: dict[str, int | None],
    levels: dict[str, dict[str, float] | None],
    data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Keep rule-eligible recordings in class order, one per patient, lowest ECG id first."""
    patients: set[str] = set()
    recordings: list[dict[str, Any]] = []
    for item in data["classes"]:
        taken = 0
        for scp, row in sorted(found, key=lambda pair: int(pair[1]["ecg_id"])):
            record = row["filename_hr"]
            rate = rates[record]
            if (
                scp != item["scp"]
                or taken == data["selection"]["max_per_class"]
                or row["patient_id"] in patients
                or not _eligible(item, data, rate, levels.get(record))
            ):
                continue
            patients.add(row["patient_id"])
            taken += 1
            recordings.append(
                {
                    "image": f"ecg-{FIRST_IMAGE + len(recordings):02d}",
                    "scp": scp,
                    "ecg_id": int(row["ecg_id"]),
                    "record": row["filename_hr"],
                    "ventricular_rate": rate,
                }
                | (
                    {
                        "st_elevation_mv": {
                            lead: levels[record][lead] for lead in item["contiguous_leads"]
                        }
                    }
                    if "contiguous_leads" in item
                    else {}
                )
            )
    return recordings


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
        for attempt in range(6):
            try:
                with urllib.request.urlopen(SOURCE + name, timeout=120) as response:
                    path.write_bytes(response.read())
                break
            except OSError:
                # PhysioNet answers the occasional request with a gateway error.
                if attempt == 5:
                    raise
                time.sleep(2**attempt)
    content = path.read_bytes()
    if checksums is not None and sha256(content).hexdigest() != checksums[name]:
        raise ValueError(f"{name} does not match the PTB-XL checksum")
    return content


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


def build(cache: Path, *, check: bool) -> list[str]:
    """Write the selection, images and attribution, or list what differs from them."""
    checksums = {
        name: digest
        for digest, name in (
            line.split() for line in _fetch(cache, "SHA256SUMS.txt").decode().splitlines()
        )
    }

    def table(name: str) -> list[dict[str, str]]:
        return list(csv.DictReader(io.StringIO(_fetch(cache, name, checksums).decode())))

    data = json.loads(DATA.read_text(encoding="utf-8"))
    attribution = json.loads((IMAGES / "attribution.json").read_text(encoding="utf-8"))
    packaged = {
        name: url for name, url in attribution["files"].items() if int(name[4:6]) < FIRST_IMAGE
    }
    excluded = {url.removeprefix(CONTENT).removesuffix(".dat") for url in packaged.values()}
    statements = {row[""]: row for row in table("scp_statements.csv")}
    found = candidates(table("ptbxl_database.csv"), statements, data, excluded)
    with ThreadPoolExecutor(8) as pool:
        signals = dict(
            zip(
                (row["filename_hr"] for _, row in found),
                pool.map(lambda pair: _signal(cache, pair[1]["filename_hr"], checksums), found),
                strict=True,
            )
        )
    rates = {record: ventricular_rate(signal) for record, signal in signals.items()}
    levels = {record: st_elevation(signal) for record, signal in signals.items()}
    recordings = select(found, rates, levels, data)
    files = dict(packaged)
    images = {}
    for recording in recordings:
        png = render(signals[recording["record"]])
        recording["sha256"] = sha256(png).hexdigest()
        images[f"{recording['image']}.png"] = png
        files[f"{recording['image']}.png"] = f"{CONTENT}{recording['record']}.dat"
    outputs = {
        DATA: (json.dumps(data | {"recordings": recordings}, indent=2) + "\n").encode(),
        IMAGES / "attribution.json": (
            json.dumps(attribution | {"files": files}, indent=2) + "\n"
        ).encode(),
        **{IMAGES / name: png for name, png in images.items()},
    }
    unused = [path for path in IMAGES.glob("ecg-*.png") if path.name not in files]
    stale = [str(path.relative_to(PACKAGE)) for path in unused] + [
        str(path.relative_to(PACKAGE))
        for path, content in outputs.items()
        if not path.is_file() or path.read_bytes() != content
    ]
    if not check:
        for path, content in outputs.items():
            path.write_bytes(content)
        for path in unused:
            path.unlink()
    return stale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="PTB-XL download cache")
    parser.add_argument("--check", action="store_true", help="report differences, write nothing")
    args = parser.parse_args()
    stale = build(args.cache, check=args.check)
    print("\n".join(stale) if stale else "PTB-XL acute care recordings are current.")
    if args.check and stale:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
