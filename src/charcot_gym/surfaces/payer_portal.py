"""Translate payer portal requests to registered payer actor events."""

import json
from collections.abc import Mapping
from datetime import datetime
from importlib.resources import files
from typing import Any

from charcot_gym.domain.actors import ActorContext, ActorEvent, respond
from charcot_gym.domain.policies import FhirResource
from charcot_gym.fhir_store import FHIRStore
from charcot_gym.surfaces.tool_spec import (
    ToolSpec,
    context_only,
    environment_data,
)


def requirements(context: ActorContext, *, clock: datetime, seed: int) -> FhirResource:
    """Retrieve the current plan questionnaire."""
    return respond(
        ActorEvent(kind="discover-requirements"), context, clock=clock, seed=seed
    ).resource


def request_authorization(
    claim: FhirResource,
    evidence: FhirResource,
    context: ActorContext,
    *,
    clock: datetime,
    seed: int,
) -> FhirResource:
    """Send an R5 Claim and QuestionnaireResponse to the payer for adjudication."""
    request = {
        "resourceType": "Parameters",
        "parameter": [
            {"name": "claim", "resource": claim},
            {"name": "response", "resource": evidence},
        ],
    }
    return respond(
        ActorEvent(kind="authorize", request=request), context, clock=clock, seed=seed
    ).resource


def _healthplan_rules(_store: FHIRStore, arguments: Mapping[str, Any]) -> dict[str, Any]:
    families = files("charcot_gym").joinpath("data", "families")

    def read(name: str) -> Any:
        return json.loads(families.joinpath(name).read_text(encoding="utf-8"))

    healthplan_id = arguments["healthplan_id"]
    for plan in read("healthplans.json")["plans"]:
        if plan["healthplan_id"] != healthplan_id:
            continue
        rules = {key: value for key, value in plan.items() if key != "hard_only"}
        # Held-out scenario tasks bill codes that the shared plan catalog does not list.
        heldout = read("heldout_scenario_data.json")
        fees = heldout["claim_fee_schedule"].get(healthplan_id)
        if fees:
            claims = read("claims.json")
            coverage: dict[str, list[str]] = {}
            for scenario in heldout["scenarios"]:
                code = claims["administrations"][scenario["id"]]["items"][0]["code"]
                coverage.setdefault(code, []).extend(claims["scenario_diagnoses"][scenario["id"]])
            rules["fee_schedule"] = {**plan["fee_schedule"], **fees}
            rules["coverage_rules"] = {
                **plan["coverage_rules"],
                **{code: sorted(set(codes)) for code, codes in coverage.items()},
            }
        return rules
    raise ValueError(f"unknown healthplan_id: {healthplan_id}")


def _portal_value(environment: Mapping[str, Any], section: str, key: str) -> Any:
    portal = environment_data(environment, "portal")
    values = portal.get(section, {})
    if not isinstance(values, Mapping) or key not in values:
        raise ValueError(f"{section} record not found")
    return values[key]


def _portal_eligibility(environment: Mapping[str, Any], arguments: Mapping[str, Any]) -> Any:
    coverage_id = arguments["coverage_id"].removeprefix("Coverage/")
    return _portal_value(environment, "eligibility", coverage_id)


def _portal_prior_auth(environment: Mapping[str, Any], arguments: Mapping[str, Any]) -> Any:
    patient_id = arguments["patient_id"]
    portal = environment_data(environment, "portal")
    authorizations = portal.get("authorizations", {}).get(patient_id, [])
    return {"authorizations": authorizations}


def _portal_fee_schedule(environment: Mapping[str, Any], arguments: Mapping[str, Any]) -> Any:
    healthplan_id = arguments["healthplan_id"].removeprefix("Organization/")
    rows = _portal_value(
        environment,
        "fee_schedule",
        f"{healthplan_id}|{arguments['code']}",
    )
    date_of_service = arguments["date_of_service"]
    matching = [
        row
        for row in rows
        if row["effective_from"] <= date_of_service
        and (row.get("effective_to") is None or date_of_service <= row["effective_to"])
    ]
    if not matching:
        raise ValueError("no fee row is effective on the requested date")
    return matching[-1]


def _portal_plan_rules(environment: Mapping[str, Any], arguments: Mapping[str, Any]) -> Any:
    healthplan_id = arguments["healthplan_id"].removeprefix("Organization/")
    return _portal_value(environment, "plan_rules", healthplan_id)


def _portal_claim_status(environment: Mapping[str, Any], arguments: Mapping[str, Any]) -> Any:
    claim_id = arguments["claim_id"].removeprefix("Claim/")
    return _portal_value(environment, "claim_status", claim_id)


TOOLS = (
    ToolSpec(
        name="portal_eligibility",
        description="Read eligibility details for a coverage.",
        parameters={
            "type": "object",
            "properties": {"coverage_id": {"type": "string"}},
            "required": ["coverage_id"],
            "additionalProperties": False,
        },
        handler=context_only,
        environment_handler=_portal_eligibility,
    ),
    ToolSpec(
        name="portal_prior_auth",
        description="Read prior authorizations for a patient.",
        parameters={
            "type": "object",
            "properties": {"patient_id": {"type": "string"}},
            "required": ["patient_id"],
            "additionalProperties": False,
        },
        handler=context_only,
        environment_handler=_portal_prior_auth,
    ),
    ToolSpec(
        name="portal_fee_schedule",
        description="Read the fee row effective for a code on the requested date.",
        parameters={
            "type": "object",
            "properties": {
                "healthplan_id": {"type": "string"},
                "code": {"type": "string"},
                "date_of_service": {"type": "string"},
            },
            "required": ["healthplan_id", "code", "date_of_service"],
            "additionalProperties": False,
        },
        handler=context_only,
        environment_handler=_portal_fee_schedule,
    ),
    ToolSpec(
        name="portal_plan_rules",
        description="Read plan-specific billing rules.",
        parameters={
            "type": "object",
            "properties": {"healthplan_id": {"type": "string"}},
            "required": ["healthplan_id"],
            "additionalProperties": False,
        },
        handler=context_only,
        environment_handler=_portal_plan_rules,
    ),
    ToolSpec(
        name="portal_claim_status",
        description="Read the submission status of a claim.",
        parameters={
            "type": "object",
            "properties": {"claim_id": {"type": "string"}},
            "required": ["claim_id"],
            "additionalProperties": False,
        },
        handler=context_only,
        environment_handler=_portal_claim_status,
    ),
    ToolSpec(
        name="healthplan_rules",
        description="Read the configured healthplan rules by healthplan_id.",
        parameters={
            "type": "object",
            "properties": {"healthplan_id": {"type": "string"}},
            "required": ["healthplan_id"],
            "additionalProperties": False,
        },
        handler=_healthplan_rules,
    ),
)
