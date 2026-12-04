"""FHIR store and terminology tools."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from charcot_gym.fhir_store import FHIRStore
from charcot_gym.surfaces.tool_spec import (
    ToolSpec,
)
from charcot_gym.terminology import terminology_search


def _search(store: FHIRStore, arguments: Mapping[str, Any]) -> dict[str, Any]:
    return {"resources": store.search(arguments["resource_type"], arguments.get("params"))}


def _read(store: FHIRStore, arguments: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "resource": store.read(arguments["resource_type"], arguments["id"]),
    }


def _create(store: FHIRStore, arguments: Mapping[str, Any]) -> dict[str, Any]:
    return {"resource": store.create(arguments["resource"])}


def _update(store: FHIRStore, arguments: Mapping[str, Any]) -> dict[str, Any]:
    resource = arguments["resource"]
    return {
        "resource": store.update(arguments["resource_type"], arguments["id"], resource),
    }


def _search_terminology(_store: FHIRStore, arguments: Mapping[str, Any]) -> list[dict[str, str]]:
    return terminology_search(
        arguments["system"],
        arguments["query"],
        arguments.get("limit", 10),
    )


TOOLS = (
    ToolSpec(
        name="fhir_search",
        description=(
            "Search FHIR resources by type. Optional subject matches subject.reference when "
            "present and has no effect on resource types without that element. "
            "Optional patient matches subject.reference for Observation, Condition, Encounter, "
            "DocumentReference, and MedicationAdministration; beneficiary.reference for Coverage; "
            "or patient.reference for Claim and ClaimResponse. References accept Patient/<id> "
            "or a bare patient id. Optional code matches any coding.code, or system|code to "
            "match both coding.system and coding.code. Date filters match resource date fields "
            "and accept eq, ge, le, gt, or lt prefixes with day or second precision; repeated "
            "date filters are ANDed. Status matches status; clinical-status matches Condition "
            "clinicalStatus; encounter accepts Encounter/<id> or a bare id. `_sort` accepts "
            "date or -date, and `_count` limits results after sorting. Applicable parameters are "
            "ANDed; empty-string parameters are ignored. Unsupported parameters return an "
            "OperationOutcome-style error listing supported parameters."
        ),
        parameters={
            "type": "object",
            "properties": {
                "resource_type": {"type": "string"},
                "params": {
                    "type": "object",
                    "properties": {
                        "subject": {"type": "string"},
                        "patient": {"type": "string"},
                        "code": {"type": "string"},
                        "date": {
                            "anyOf": [
                                {"type": "string"},
                                {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            ]
                        },
                        "status": {"type": "string"},
                        "clinical-status": {"type": "string"},
                        "encounter": {"type": "string"},
                        "_sort": {"type": "string", "enum": ["date", "-date"]},
                        "_count": {"type": "integer", "minimum": 0},
                    },
                    "additionalProperties": True,
                },
            },
            "required": ["resource_type"],
            "additionalProperties": False,
        },
        handler=_search,
    ),
    ToolSpec(
        name="fhir_read",
        description="Read a FHIR resource by type and id.",
        parameters={
            "type": "object",
            "properties": {"resource_type": {"type": "string"}, "id": {"type": "string"}},
            "required": ["resource_type", "id"],
            "additionalProperties": False,
        },
        handler=_read,
    ),
    ToolSpec(
        name="fhir_create",
        description="Create a FHIR resource in the task store.",
        parameters={
            "type": "object",
            "properties": {"resource": {"type": "object"}},
            "required": ["resource"],
            "additionalProperties": False,
        },
        handler=_create,
    ),
    ToolSpec(
        name="fhir_update",
        description="Replace a FHIR resource in the task store.",
        parameters={
            "type": "object",
            "properties": {
                "resource_type": {"type": "string"},
                "id": {"type": "string"},
                "resource": {"type": "object"},
            },
            "required": ["resource_type", "id", "resource"],
            "additionalProperties": False,
        },
        handler=_update,
    ),
    ToolSpec(
        name="terminology_search",
        description="Search bundled terminology by display name or synonym.",
        parameters={
            "type": "object",
            "properties": {
                "system": {"type": "string"},
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 10, "minimum": 1},
            },
            "required": ["system", "query"],
            "additionalProperties": False,
        },
        handler=_search_terminology,
    ),
)
