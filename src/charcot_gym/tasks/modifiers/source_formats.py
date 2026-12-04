"""Build laboratory report facts and render them as source formats."""

from __future__ import annotations

import csv
import io
import json
import random
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

from charcot_gym.tasks.scenarios import NAMES, _choose_panels
from charcot_gym.world.lab_generation import _CurrentContext, _draw_current
from charcot_gym.world.lab_values import _reference_range
from charcot_gym.world.parameters import load_calibration


@dataclass(frozen=True)
class LabResult:
    """One result with its patient-specific reference interval."""

    code: str
    display: str
    value: float | int
    unit: str
    low: float
    high: float
    flag: str
    comment: str = ""


@dataclass(frozen=True)
class LabReport:
    """Patient identity, specimen timing, and laboratory results."""

    name: str
    dob: str
    mrn: str
    sex: str
    accession: str
    collected: str
    reported: str
    results: tuple[LabResult, ...]
    scenario: str = "routine"


def preliminary_report(report: LabReport) -> LabReport:
    """Vary one chemistry result without disturbing coupled blood counts or lipids."""
    if not report.results:
        return report
    target = next(
        r for r in report.results if r.code in {"2345-7", "2160-0", "2823-3", "2951-2", "3094-0"}
    )
    calibration = load_calibration()
    parameters = calibration["analyte_parameters"][target.code]
    for factor in (1.05, 0.95):
        value = round(target.value * factor, parameters["precision"])
        if (
            value != target.value
            and parameters["physiologic_min"] <= value <= parameters["physiologic_max"]
        ):
            return replace(
                report,
                results=tuple(
                    replace(r, value=value) if r.code == target.code else r for r in report.results
                ),
            )
    raise ValueError("Could not vary a preliminary chemistry result.")


def build_facts(seed: int) -> LabReport:
    """Draw patient-specific coupled panels from the bundled calibration."""
    rng = random.Random(seed)
    root = Path(__file__).resolve().parents[2]
    calibration = load_calibration()
    analytes = json.loads((root / "data/loinc_subset.json").read_text())
    scenarios = json.loads((root / "data/families/scenarios.json").read_text())["scenarios"]
    scenario = rng.choice(
        [s for s in scenarios if s["id"] in {"routine", "hypokalemia", "uncontrolled_diabetes"}]
    )
    panels = _choose_panels(rng, scenario["panels"], calibration) | {"CBC + ANC"}
    codes = {"718-7", "4544-3", "6690-2", "751-8"}
    codes.update(rng.sample(["2345-7", "2160-0"], rng.randint(1, 2)))
    analytes = [
        entry for entry in analytes if entry["code"] in codes or entry.get("panel") in panels
    ]
    for entry in analytes:
        entry["precision"] = calibration["analyte_parameters"][entry["code"]]["precision"]
    sex = rng.choice(["female", "male"])
    fraction = calibration["hematology_coupling"]["neutrophil_fraction"]
    for _ in range(10_000):
        current = _draw_current(
            _CurrentContext(rng, scenario, analytes, [], calibration, None, None, None, sex)
        )
        by_code = {item["entry"]["code"]: item["value"] for item in current}
        if fraction["min"] <= by_code["751-8"] / by_code["6690-2"] <= fraction["max"]:
            break
    else:
        raise ValueError("Could not sample a coupled routine blood count.")
    results = []
    for item in current:
        entry, value = item["entry"], item["value"]
        reference = _reference_range(entry, sex, calibration)
        low, high = reference["min"], reference["max"]
        results.append(
            LabResult(
                entry["code"],
                entry["display"],
                value,
                entry["unit"],
                low,
                high,
                "L" if value < low else "H" if value > high else "N",
                "Specimen quality acceptable.",
            )
        )
    rng.shuffle(results)
    month, day = rng.sample(range(1, 13), 2)
    collected = date(rng.randint(2023, 2025), month, day)
    reported = collected.replace(day=rng.randint(18, 28))
    return LabReport(
        " ".join(rng.choice(NAMES)),
        (date(1950, 1, 1) + timedelta(days=rng.randrange(20_000))).isoformat(),
        f"SYN-{seed}",
        sex,
        f"LAB-{seed}",
        collected.isoformat(),
        reported.isoformat(),
        tuple(results),
        scenario["id"],
    )


LEVEL_FORMATS = {
    "f0": ("table", "key_value"),
    "f1": ("narrative",),
    "f2": ("csv", "hl7", "paged_text", "reordered"),
    "f3": ("superseded", "converted_units", "ambiguous_date", "same_name", "impossible"),
    "f4": ("paged_inbox", "attachment", "split_attachments"),
}


def _flag(result: LabResult) -> str:
    return "L" if result.value < result.low else "H" if result.value > result.high else "N"


def _header(report: LabReport) -> str:
    return (
        f"Synthetic Laboratory Report | {report.accession}\n"
        f"Patient: {report.name} | DOB: {report.dob} | MRN: {report.mrn} | Sex: {report.sex}\n"
        f"Collected: {report.collected} | Reported: {report.reported}\n"
    )


def _table(report: LabReport) -> str:
    rows = ["LOINC | Test | Result | UCUM | Reference | Flag | Comment"]
    rows.extend(
        f"{r.code} | {r.display} | {r.value} | {r.unit} | "
        f"{r.low}-{r.high} | {_flag(r)} | {r.comment}"
        for r in report.results
    )
    return _header(report) + "\n".join(rows) + "\n"


def _key_value(report: LabReport) -> str:
    return (
        _header(report)
        + "\n".join(
            f"{r.display} ({r.code}): {r.value} {r.unit}; reference {r.low}-{r.high}; "
            f"flag {_flag(r)}; comment {r.comment}"
            for r in report.results
        )
        + "\n"
    )


def _narrative(report: LabReport) -> str:
    return (
        _header(report)
        + "\n".join(
            f"The {r.display} (LOINC {r.code}) was {r.value} {r.unit} "
            f"(reference {r.low}-{r.high}; flag {_flag(r)}). Lab comment: {r.comment}"
            for r in report.results
        )
        + "\n"
    )


def _csv(report: LabReport) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["LOINC", "Test", "Result", "UCUM", "Low", "High", "Flag", "Comment"])
    for r in report.results:
        writer.writerow([r.code, r.display, r.value, r.unit, r.low, r.high, _flag(r), r.comment])
    return _header(report) + stream.getvalue()


def _hl7(report: LabReport) -> str:
    collected = report.collected.replace("-", "")
    reported = report.reported.replace("-", "")
    given, family = report.name.split(" ", 1)
    rows = [
        f"MSH|^~\\&|SYNTHLAB|LAB|CHART|GYM|{reported}||ORU^R01|{report.accession}|P|2.5.1",
        f"PID|1||{report.mrn}||{family}^{given}||"
        f"{report.dob.replace('-', '')}|{report.sex[0].upper()}",
        f"OBR|1||{report.accession}|LAB^Laboratory panel|||{collected}"
        f"|||||||||||||||{reported}|||F",
    ]
    for index, r in enumerate(report.results, 1):
        rows.append(
            f"OBX|{index}|NM|{r.code}^{r.display}^LN||{r.value}|{r.unit}^^UCUM|"
            f"{r.low}-{r.high}|{_flag(r)}|||F|||{collected}"
        )
        rows.append(f"NTE|{index}||{r.comment}")
    return "\n".join(rows) + "\n"


def _paged_text(report: LabReport) -> str:
    pages = [report.results[:3], report.results[3:]]
    return "\f".join(
        _table(replace(report, results=rows))
        + f"Page {index} of 2 | {report.accession} | End of page\n"
        for index, rows in enumerate(pages, 1)
    )


def _reordered(report: LabReport) -> str:
    return (
        _header(report)
        + "UCUM | Reference | LOINC | Flag | Result | Test | Comment\n"
        + "\n".join(
            f"{r.unit} | {r.low}-{r.high} | {r.code} | {_flag(r)} | "
            f"{r.value} | {r.display} | {r.comment}"
            for r in report.results
        )
        + "\n"
    )


def render_report(report: LabReport, format: str) -> str:
    """Render facts in a named source format without consuming global randomness."""
    renderers = {
        "table": _table,
        "key_value": _key_value,
        "narrative": _narrative,
        "csv": _csv,
        "hl7": _hl7,
        "paged_text": _paged_text,
        "reordered": _reordered,
    }
    if format in renderers:
        return renderers[format](report)
    if format not in {name for formats in LEVEL_FORMATS.values() for name in formats}:
        raise ValueError(f"unknown source format: {format}")
    if not report.results:
        return _table(report)
    if format == "superseded":
        earlier = preliminary_report(report)
        return (
            "Report status: preliminary\n"
            + _table(earlier)
            + ("Report status: amended final\n" + _table(report))
        )
    if format == "converted_units":
        factors = {"2345-7": (18.016, "mmol/L"), "2160-0": (1 / 88.42, "umol/L")}
        rows = tuple(
            replace(
                r,
                value=round(r.value / factors[r.code][0], 6),
                unit=factors[r.code][1],
                low=r.low / factors[r.code][0],
                high=r.high / factors[r.code][0],
            )
            if r.code in factors
            else r
            for r in report.results
        )
        return _table(replace(report, results=rows))
    if format == "ambiguous_date":
        return _table(
            replace(
                report,
                collected=date.fromisoformat(report.collected).strftime("%d/%m/%Y"),
                reported=date.fromisoformat(report.reported).strftime("%d/%m/%Y"),
            )
        )
    if format == "same_name":
        foreign = replace(
            preliminary_report(report),
            dob="1974-09-21",
            mrn=report.mrn + "-OTHER",
        )
        return _table(foreign) + _table(report)
    if format == "impossible":
        return _table(
            replace(
                report,
                results=tuple(
                    replace(r, value=impossible_result(report)[1], flag="H", comment="")
                    if r.code == impossible_result(report)[0]
                    else r
                    for r in report.results
                ),
            )
        )
    if format in LEVEL_FORMATS["f4"]:
        return _table(report)
    raise ValueError(f"unknown source format: {format}")


def impossible_result(report: LabReport) -> tuple[str, float]:
    """Select a seeded analyte and a physiologically impossible high value."""
    limits = {"2823-3": 44, "2345-7": 20000, "2160-0": 500}
    row = next(r for r in report.results if r.code in limits)
    return row.code, limits[row.code]
