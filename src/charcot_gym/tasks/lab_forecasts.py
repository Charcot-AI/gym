"""Reproducible synthetic cases for direct follow-up lab forecasts."""

from dataclasses import dataclass
from itertools import product
from random import Random


@dataclass(frozen=True)
class LabHistory:
    """Same-analyte observations on days relative to the forecast cutoff."""

    endpoint: str
    readings: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class LabCase:
    """A historical input and its separately held follow-up observation."""

    history: LabHistory
    follow_up_day: int
    realized: float


LABS = {
    "hba1c": (7.0, 0.7, "%"),
    "creatinine": (1.1, 0.22, "mg/dL"),
    "egfr": (77.0, 14.0, "mL/min/1.73m2"),
    "glucose": (112.0, 21.0, "mg/dL"),
    "ldl": (115.0, 24.0, "mg/dL"),
}
CONTEXTS = (1, 2, 3, 6, 12)


def synthetic_labs(seeds: int, *, calibration: bool = False) -> list[LabCase]:
    """Generate paired cases, with a disjoint seed namespace for calibration."""
    if seeds < 1:
        raise ValueError("Use at least one seed per lab and context size.")
    return [
        _lab_case(endpoint, count, seed, calibration=calibration)
        for endpoint, count, seed in product(LABS, CONTEXTS, range(seeds))
    ]


def _lab_case(endpoint: str, count: int, seed: int, *, calibration: bool) -> LabCase:
    rng = Random(f"lab-forecast:{calibration}:{endpoint}:{seed}")
    center, scale, _ = LABS[endpoint]
    patient = max(0.1, rng.gauss(center, scale))
    cadence = rng.randint(12, 24)
    days = [-rng.randint(0, min(14, cadence - 1))]
    for _ in range(count - 1):
        days.append(days[-1] - rng.randint(cadence - 7, cadence + 7))
    drift = rng.gauss(0, scale / 140)
    realized_day = days[0] + rng.randint(max(cadence - 7, 1 - days[0]), cadence + 7)
    if seed % 7 == 0:
        realized_day = min(90, realized_day + rng.randint(21, 60))

    def read(day: int) -> float:
        return round(max(0.01, patient + day * drift + rng.gauss(0, scale / 3)), 3)

    readings = tuple((day, read(day)) for day in reversed(days))
    realized = read(realized_day)
    if seed % 5 == 0:
        realized = round(max(0.01, realized + rng.gauss(0, scale)), 3)
    return LabCase(LabHistory(endpoint, readings), realized_day, realized)
