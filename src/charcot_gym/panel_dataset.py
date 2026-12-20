"""Care panels as Clinical State Protocol datasets."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from functools import cache
from hashlib import sha256
from importlib import import_module, metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from charcot_gym.panel import MINUTES_PER_DAY

if TYPE_CHECKING:
    from charcot_gym.task import Task

GYM_FILE = "gym.json"
_DISTRIBUTION = "clinical-state"
_HISTORY_MEMBERS = ("profile", "cut", "availability", "coverage", "items", "samples")
# A receipt depends only on the history and the cutoff, so equal histories share theirs.
_RECEIPTS: dict[tuple[str, str], dict[str, str]] = {}


@cache
def _protocol() -> Any:
    version = metadata.version(_DISTRIBUTION)
    if not version.startswith("0.2."):
        raise RuntimeError(f"care panels need {_DISTRIBUTION} 0.2, found {version}")
    # An unrelated distribution named csp installs the same module name.
    if metadata.packages_distributions().get("csp") != [_DISTRIBUTION]:
        raise RuntimeError(f"the installed csp module does not come from {_DISTRIBUTION} alone")
    import_module("csp.fhir")
    return import_module("csp")


def _history_text(value: Any) -> str:
    # The digest tells 1 from 1.0 and ignores key order, so the comparison does the same.
    return json.dumps(value, sort_keys=True)


def _instant(start: datetime, minutes: int) -> str:
    # One spelling per instant keeps snapshot digests stable.
    return (start.astimezone(UTC) + timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z")


class PanelHistory:
    """The chart history of a care panel, with the task design that Gym adds to it."""

    def __init__(self, task: Task) -> None:
        panel = task.panel
        if panel is None:
            raise ValueError("only care panel tasks have a chart history")
        csp = _protocol()
        self._query = csp.query
        self._start = panel.start
        self.source = source = csp.Source()
        source.profile = csp.fhir.PROFILE
        source.cut = _instant(panel.start, panel.horizon_days * MINUTES_PER_DAY)
        # A task whose event times were derived, not recorded, says so for the whole history.
        declared = task.metadata.get("availability")
        if declared not in {None, "assumed"}:
            raise ValueError(f"unsupported care panel availability: {declared}")
        source.availability = declared
        source.coverage = [
            {"subject": f"Patient/{patient}", "cut": source.cut} for patient in panel.patients
        ]
        versions: Counter[str] = Counter()
        released: set[tuple[str, int]] = set()

        def add(resource: dict[str, Any], minute: int, availability: str | None) -> dict[str, str]:
            if not resource.get("id"):
                raise ValueError("a care panel resource needs an id")
            # The whole resource is the content, so a read returns what the chart holds.
            envelope = csp.fhir.to_item(resource)
            reference = envelope["reference"]
            # The protocol cannot order two versions of a resource released at one instant.
            if (reference, minute) in released:
                raise ValueError(f"{reference} has two versions at panel minute {minute}")
            released.add((reference, minute))
            versions[reference] += 1
            item = source.add(
                reference,
                content=resource,
                available_at=_instant(panel.start, minute),
                availability=availability,
                version=str(versions[reference]),
                type=envelope.get("type"),
                subject=envelope.get("subject"),
                context=envelope.get("context"),
                valid_time=envelope.get("validTime"),
            )
            return {"reference": item["reference"], "version": item["version"]}

        self.design = design = task.model_dump(mode="json")
        for entry in design["initial_state"].pop("entry"):
            if set(entry) != {"resource"}:
                raise ValueError("a care panel holds bundle entries with a resource only")
            # Gym has no record of when the history became readable.
            add(entry["resource"], 0, "assumed")
        earlier = None
        for event in sorted(design["panel"]["events"], key=lambda event: event["at_minutes"]):
            # A cutoff cannot separate two sessions of one minute, so the earlier session's
            # receipt would list resources that only the later event delivers.
            if event["resources"] and event["at_minutes"] == earlier:
                raise ValueError(
                    f"event {event['id']} delivers resources at panel minute "
                    f"{event['at_minutes']}, after another event of that minute"
                )
            earlier = event["at_minutes"]
            event["resources"] = [
                add(resource, event["at_minutes"], None) for resource in event["resources"]
            ]
            source.samples.append(
                {
                    "id": event["id"],
                    "episode": task.id,
                    # No subject, so the snapshot is the whole chart the session's receipt names.
                    "request": {"asOf": _instant(panel.start, event["at_minutes"])},
                }
            )
        self._content = sha256(
            _history_text([getattr(source, member) for member in _HISTORY_MEMBERS]).encode()
        ).hexdigest()

    def receipt(self, minute: int) -> dict[str, str]:
        """Return the cutoff and snapshot digest of the history at a panel minute."""
        # Episodes of one panel ask for the same minutes, and the history does not change.
        as_of = _instant(self._start, minute)
        key = (self._content, as_of)
        if key not in _RECEIPTS:
            _, receipt = self._query({"asOf": as_of}, self.source)
            _RECEIPTS[key] = {"asOf": as_of, "snapshotDigest": receipt["snapshotDigest"]}
        return _RECEIPTS[key].copy()


def write_panel_dataset(task: Task, directory: str | Path) -> None:
    """Write a care panel as a dataset directory with its Gym task file."""
    history = PanelHistory(task)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    card = (
        f"# {task.id}\n\n"
        "A synthetic Charcot Gym care panel in the Clinical State Protocol dataset layout. "
        f"`{GYM_FILE}` holds the task design that Gym adds to the history.\n"
    )
    if task.canary is not None:
        card += f"\n{task.canary}\n"
    (directory / "README.md").write_text(card, encoding="utf-8")
    history.source.save(directory)
    (directory / GYM_FILE).write_text(
        json.dumps(history.design, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def read_panel_dataset(directory: str | Path) -> tuple[dict[str, Any], Any]:
    """Return the task that a dataset directory describes, and the history it holds."""
    design: dict[str, Any] = json.loads((Path(directory) / GYM_FILE).read_text(encoding="utf-8"))
    written = _protocol().Source(directory)
    items = {(item["reference"], item["version"]): item["content"] for item in written.items}
    delivered = set()
    for event in design["panel"]["events"]:
        keys = [(pointer["reference"], pointer["version"]) for pointer in event["resources"]]
        delivered.update(keys)
        missing = [key for key in keys if key not in items]
        if missing:
            raise ValueError(f"{'/'.join(missing[0])} is not in the dataset")
        event["resources"] = [items[key] for key in keys]
    design["initial_state"]["entry"] = [
        {"resource": content} for key, content in items.items() if key not in delivered
    ]
    return design, written


def require_written_history(task: Task, written: Any) -> None:
    """Refuse a dataset that is not the history Gym builds from its task.

    An episode computes its receipts from the task, so they are only evidence of the dataset
    when both hold the same items, marks and coverage.
    """
    built = PanelHistory(task).source
    for member in _HISTORY_MEMBERS:
        if _history_text(getattr(written, member)) != _history_text(getattr(built, member)):
            raise ValueError(f"the {member} of dataset {task.id} differ from its task")
