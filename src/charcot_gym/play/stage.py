"""Where each tool lives in the game room."""

from __future__ import annotations

from charcot_gym.viz.trace import ACTION_CATEGORIES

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
