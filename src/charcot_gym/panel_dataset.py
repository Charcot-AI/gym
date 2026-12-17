"""Care panels as Clinical State Protocol datasets."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from functools import cache
from importlib import import_module, metadata
from pathlib import Path
from typing import Any

from charcot_gym.panel import MINUTES_PER_DAY
from charcot_gym.task import Task

GYM_FILE = "gym.json"
PANEL_DATASETS = Path(__file__).parent / "data" / "panels"
_DISTRIBUTION = "clinical-state"
_INSTALL = "panel datasets need the csp extra: pip install 'charcot-gym[csp]'"
_ENVELOPE = ("type", "subject", "context", "validTime")


@cache
def _protocol() -> Any:
    try:
        version = metadata.version(_DISTRIBUTION)
    except metadata.PackageNotFoundError:
        raise RuntimeError(_INSTALL) from None
    if not version.startswith("0.2."):
        raise RuntimeError(f"panel datasets need {_DISTRIBUTION} 0.2, found {version}")
    # An unrelated distribution named csp installs the same module name.
    if metadata.packages_distributions().get("csp") != [_DISTRIBUTION]:
        raise RuntimeError(f"the installed csp module does not come from {_DISTRIBUTION} alone")
    try:
        import_module("csp.fhir")
        return import_module("csp")
    except ImportError:
        raise RuntimeError(_INSTALL) from None


def _instant(start: datetime, minutes: int) -> str:
    # One spelling per instant keeps snapshot digests stable.
    return (start.astimezone(UTC) + timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z")


def write_panel_dataset(task: Task, directory: str | Path) -> None:
    """Write a care panel as a dataset directory with its Gym task file."""
    panel = task.panel
    if panel is None:
        raise ValueError("only care panel tasks have a panel dataset")
    csp = _protocol()
    source = csp.Source()
    source.profile = csp.fhir.PROFILE
    source.cut = _instant(panel.start, panel.horizon_days * MINUTES_PER_DAY)
    source.coverage = [
        {"subject": f"Patient/{patient}", "cut": source.cut} for patient in panel.patients
    ]
    versions: Counter[str] = Counter()
    released: set[tuple[str, int]] = set()

    def add(resource: dict[str, Any], minute: int, availability: str | None) -> dict[str, str]:
        if not resource.get("id"):
            raise ValueError("a panel dataset resource needs an id")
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
            **{
                name: envelope.get(key)
                for name, key in zip(
                    ("type", "subject", "context", "valid_time"), _ENVELOPE, strict=True
                )
            },
        )
        return {"reference": item["reference"], "version": item["version"]}

    design = task.model_dump(mode="json")
    for entry in design["initial_state"].pop("entry"):
        if set(entry) != {"resource"}:
            raise ValueError("a panel dataset holds bundle entries with a resource only")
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
    source.save(directory)
    (directory / GYM_FILE).write_text(
        json.dumps(design, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )


class PanelDataset:
    """A care panel read from a dataset directory and its Gym task file."""

    def __init__(self, directory: str | Path) -> None:
        csp = _protocol()
        self._query = csp.query
        self._source = csp.Source(directory)
        self._receipts: dict[int, dict[str, str]] = {}
        design = json.loads((Path(directory) / GYM_FILE).read_text(encoding="utf-8"))
        self._start = datetime.fromisoformat(design["panel"]["start"])
        items = {(item["reference"], item["version"]): item for item in self._source.items}
        delivered = set()
        for event in design["panel"]["events"]:
            keys = [(pointer["reference"], pointer["version"]) for pointer in event["resources"]]
            delivered.update(keys)
            event["resources"] = [self._content(items, key, event["at_minutes"]) for key in keys]
        design["initial_state"]["entry"] = [
            {"resource": self._content(items, key, 0)} for key in items if key not in delivered
        ]
        self.task = Task.model_validate(design)

    def _content(
        self, items: dict[tuple[str, str], dict[str, Any]], key: tuple[str, str], minute: int
    ) -> Any:
        item = items.get(key)
        # A receipt is only evidence when the history releases a version when Gym delivers it.
        if item is None or item["availableAt"] != _instant(self._start, minute):
            raise ValueError(f"{'/'.join(key)} is not in the dataset at panel minute {minute}")
        return item["content"]

    def receipt(self, minute: int) -> dict[str, str]:
        """Return the cutoff and snapshot digest of the history at a panel minute."""
        # Episodes of one panel ask for the same minutes, and the history does not change.
        if minute not in self._receipts:
            as_of = _instant(self._start, minute)
            _, receipt = self._query({"asOf": as_of}, self._source)
            self._receipts[minute] = {"asOf": as_of, "snapshotDigest": receipt["snapshotDigest"]}
        return self._receipts[minute].copy()


def load_panel_datasets(directory: str | Path | None = None) -> list[PanelDataset]:
    """Open every panel dataset under a directory, by default the public ones."""
    root = Path(directory) if directory is not None else PANEL_DATASETS
    return [PanelDataset(path.parent) for path in sorted(root.glob(f"*/{GYM_FILE}"))]
