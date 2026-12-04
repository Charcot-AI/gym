"""Project an internal timeline into a validated FHIR R5 collection."""

from copy import deepcopy
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from charcot_gym.fhir_validation import require_valid_resource
from charcot_gym.world.trajectory import Timeline


class WorldSlice(BaseModel):
    """The FHIR bundle shared by task generators and surfaces."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bundle: dict[str, Any]

    @field_validator("bundle")
    @classmethod
    def _validate_bundle(cls, bundle: dict[str, Any]) -> dict[str, Any]:
        if bundle.get("resourceType") != "Bundle" or bundle.get("type") != "collection":
            raise ValueError("Expected an R5 collection Bundle")
        require_valid_resource(bundle)
        return bundle


def outpatient_encounter(bundle: dict[str, Any]) -> dict[str, Any]:
    """Resolve the one patient and its encounter for a simulation."""
    entries: list[dict[str, dict[str, Any]]] = bundle.get("entry", [])
    if any(not entry.get("resource", {}).get("id") for entry in entries):
        raise ValueError("All initial world resources must have IDs")
    patients = [
        entry["resource"] for entry in entries if entry["resource"]["resourceType"] == "Patient"
    ]
    encounters = [
        entry["resource"] for entry in entries if entry["resource"]["resourceType"] == "Encounter"
    ]
    if len(patients) != 1 or len(encounters) != 1:
        raise ValueError("Expected exactly one patient and encounter in the initial state")
    patient, encounter = patients[0], encounters[0]
    if encounter.get("subject", {}).get("reference") != f"Patient/{patient['id']}":
        raise ValueError("The encounter must belong to the simulated patient")
    return encounter


def export_r5(timeline: Timeline, *, at: datetime, initial_state: WorldSlice) -> WorldSlice:
    """Export whole resources, including security labels and inline extensions, at a cutoff."""
    if at.utcoffset() is None or at < timeline.start:
        raise ValueError("Export cutoff must be timezone-aware and not precede the timeline")
    bundle = deepcopy(initial_state.bundle)
    encounter = outpatient_encounter(bundle)
    entries = bundle["entry"]
    encounter.setdefault("actualPeriod", {"start": timeline.start.isoformat()})
    references = {
        "subject": {"reference": encounter["subject"]["reference"]},
        "encounter": {"reference": f"Encounter/{encounter['id']}"},
    }
    keys = {(entry["resource"]["resourceType"], entry["resource"].get("id")) for entry in entries}
    for index, event in enumerate(timeline.events, start=1):
        if event.at > at:
            break
        resource = deepcopy(dict(event.resource))
        for field, reference in references.items():
            original = resource.get(field, {})
            annotations = {
                key: original[key]
                for key in ("extension", "_reference")
                if isinstance(original, dict) and key in original
            }
            resource[field] = reference | annotations
        resource["id"] = f"simulation-{index}"
        key = (resource["resourceType"], resource["id"])
        if key in keys:
            raise ValueError("A simulated resource ID collides with the initial state")
        keys.add(key)
        entries.append({"resource": resource})
    return WorldSlice(bundle=bundle)
