"""Where each tool lives in the game room."""

from __future__ import annotations

import json
from functools import cache
from importlib.resources import files
from typing import Any, Literal

from charcot_gym.viz.trace import ACTION_CATEGORIES

Study = Literal["laboratory", "imaging", "clinical"]

PLACES = {
    "chart": {"fhir_create", "fhir_read", "fhir_search", "fhir_update"},
    "inbox": {"inbox_attachment_get", "inbox_get", "inbox_list"},
    "payer": {
        "healthplan_rules",
        "portal_claim_status",
        "portal_eligibility",
        "portal_fee_schedule",
        "portal_plan_rules",
        "portal_prior_auth",
    },
    "library": {
        "evidence_search",
        "list_codes",
        "review_prior",
        "search_references",
        "terminology_search",
    },
    "bedside": {"ask_patient", "clinical_score", "examine", "intervene", "order_test"},
    "clock": {"schedule_wake", "sleep_until_next_event", "wait"},
    "notes": {"memory_read", "memory_write", "record_assessment"},
    "desk": {"ask_clinician", "reply"},
}
_PLACE = {tool: place for place, tools in PLACES.items() for tool in tools}
_VERB = {tool: verb for verb, tools in ACTION_CATEGORIES.items() for tool in tools}


def place(tool: str) -> str:
    """Return the station of a tool; tools without one share a generic terminal."""
    return _PLACE.get(tool, "terminal")


def verb(tool: str) -> str:
    """Return what using a tool looks like: read, write, message, clinical, clock, or other."""
    return _VERB.get(tool, "other")


def study(code: str) -> Study | None:
    """Return where a test is done, from the class LOINC gives its code; None when it has none."""
    found = _loinc_classes().get(code)
    if found is None:
        return None
    name, kind = found
    if kind == 1:
        return "laboratory"
    return "imaging" if name == "RAD" else "clinical"


def staged(action: dict[str, Any] | None) -> dict[str, str | None]:
    """Return what the page needs to stage an action: its station, its verb and its kind of test."""
    tool = action.get("name") if action and action.get("type") == "tool" else None
    arguments = action.get("arguments") if action and tool == "order_test" else None
    code = arguments.get("code") if isinstance(arguments, dict) else None
    return {
        "place": place(tool) if tool else None,
        "verb": verb(tool) if tool else None,
        "study": study(code) if isinstance(code, str) else None,
    }


@cache
def _loinc_classes() -> dict[str, tuple[str, int]]:
    text = files("charcot_gym").joinpath("data", "loinc_classes.json").read_text("utf-8")
    return {code: (entry["class"], entry["class_type"]) for code, entry in json.loads(text).items()}
