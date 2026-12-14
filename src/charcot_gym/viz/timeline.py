"""Project FHIR R5 resources of public tasks onto per-patient timeline lanes."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from charcot_gym.fhir_store import PATIENT_REFERENCE_FIELDS
from charcot_gym.task import Task

Source = Literal["history", "panel"]

_DATE_TIME = re.compile(
    r"(?P<year>\d{4})(?:-(?P<month>\d{2})(?:-(?P<day>\d{2})"
    r"(?:T(?P<time>\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)(?P<zone>Z|[+-]\d{2}:\d{2}))?)?)?"
)


@dataclass(frozen=True)
class Interval:
    """A period with a verifiable start and end."""

    kind: str
    start: datetime
    end: datetime
    source: Source


@dataclass(frozen=True)
class Point:
    """A dated FHIR element; medication orders are orders, never periods of use."""

    kind: str
    at: datetime
    source: Source


@dataclass(frozen=True)
class PatientLane:
    """The dated resources of one patient."""

    patient: str
    intervals: tuple[Interval, ...]
    points: tuple[Point, ...]


@dataclass(frozen=True)
class TaskTimeline:
    """The patient lanes of one task and the start of its panel clock, if any."""

    task_id: str
    panel_start: datetime | None
    lanes: tuple[PatientLane, ...]


def project_tasks(task_ids: Sequence[str], public_tasks: Iterable[Task]) -> list[TaskTimeline]:
    """Return timelines for known public tasks and refuse any other identifier."""
    tasks = {task.id: task for task in public_tasks if task.split == "public"}
    unknown = [task_id for task_id in task_ids if task_id not in tasks]
    if unknown:
        raise ValueError(f"not a known public task: {', '.join(unknown)}")
    return [_timeline(tasks[task_id]) for task_id in task_ids]


def _timeline(task: Task) -> TaskTimeline:
    latest: dict[tuple[str, str], tuple[Mapping[str, Any], Source]] = {}
    for index, (resource, source) in enumerate(_resources(task)):
        # Use the latest version without changing where the resource first appeared.
        key = (str(resource.get("resourceType")), str(resource.get("id", f"#{index}")))
        _, origin = latest.pop(key, (resource, source))
        latest[key] = (resource, origin)
    patients = [
        str(resource["id"])
        for resource, _ in latest.values()
        if resource.get("resourceType") == "Patient" and "id" in resource
    ]
    intervals: dict[str, list[Interval]] = {patient: [] for patient in patients}
    points: dict[str, list[Point]] = {patient: [] for patient in patients}
    for resource, source in latest.values():
        patient = _patient(resource)
        if patient is None:
            continue
        for item in _marks(resource, source):
            if isinstance(item, Interval):
                intervals.setdefault(patient, []).append(item)
            else:
                points.setdefault(patient, []).append(item)
    lanes = tuple(
        PatientLane(
            patient,
            tuple(sorted(intervals.get(patient, []), key=lambda item: item.start)),
            tuple(sorted(points.get(patient, []), key=lambda item: item.at)),
        )
        for patient in dict.fromkeys([*intervals, *points])
    )
    return TaskTimeline(task.id, task.panel.start if task.panel else None, lanes)


def _resources(task: Task) -> Iterator[tuple[Mapping[str, Any], Source]]:
    for entry in task.initial_state.get("entry", []):
        if isinstance(entry, Mapping) and isinstance(resource := entry.get("resource"), Mapping):
            yield resource, "history"
    if task.panel is not None:
        for event in sorted(task.panel.events, key=lambda event: event.at_minutes):
            for resource in event.resources:
                yield resource, "panel"


def _patient(resource: Mapping[str, Any]) -> str | None:
    field = PATIENT_REFERENCE_FIELDS.get(str(resource.get("resourceType")))
    reference = resource.get(field, {}) if field else {}
    target = reference.get("reference") if isinstance(reference, Mapping) else None
    if isinstance(target, str) and target.startswith("Patient/"):
        return target.removeprefix("Patient/")
    return None


def _marks(resource: Mapping[str, Any], source: Source) -> Iterator[Interval | Point]:
    kind = resource.get("resourceType")
    if kind == "Encounter":
        yield from _period("encounter", resource.get("actualPeriod"), source)
    elif kind == "Observation":
        yield from _point("observation", resource.get("effectiveDateTime"), source)
    elif kind == "ServiceRequest":
        yield from _point("service_request", resource.get("occurrenceDateTime"), source)
    elif kind == "Procedure":
        yield from _point("procedure", resource.get("occurrenceDateTime"), source)
        yield from _period("procedure", resource.get("occurrencePeriod"), source)
    elif kind == "MedicationRequest":
        yield from _point("medication_order", resource.get("authoredOn"), source)


def _point(kind: str, value: Any, source: Source) -> Iterator[Point]:
    if (at := _instant(value)) is not None:
        yield Point(kind, at, source)


def _period(kind: str, period: Any, source: Source) -> Iterator[Interval | Point]:
    if not isinstance(period, Mapping):
        return
    start = _instant(period.get("start"))
    end = _instant(period.get("end"), upper=True)
    if start is not None and end is not None and start <= end:
        yield Interval(kind, start, end, source)
    elif start is not None:
        # An open or inconsistent period shows only its start.
        yield Point(kind, start, source)


def _instant(value: Any, *, upper: bool = False) -> datetime | None:
    """Normalize a FHIR date or dateTime to UTC; partial dates cover their whole period."""
    if not isinstance(value, str) or (match := _DATE_TIME.fullmatch(value)) is None:
        return None
    year, month, day = (match.group(name) for name in ("year", "month", "day"))
    try:
        if match.group("time") is not None:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)
        start = datetime(int(year), int(month or 1), int(day or 1), tzinfo=UTC)
    except ValueError:
        return None
    if not upper:
        return start
    if day is not None:
        following = start + timedelta(days=1)
    elif month is not None:
        following = start.replace(year=start.year + start.month // 12, month=start.month % 12 + 1)
    else:
        following = start.replace(year=start.year + 1)
    return following - timedelta(microseconds=1)
