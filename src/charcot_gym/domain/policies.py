"""Execute registered clinical and payer rules over FHIR R5 resources."""

from collections.abc import Callable
from copy import deepcopy
from datetime import date, datetime
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, model_validator

from charcot_gym.fhir_validation import FHIRValidationError, require_valid_resource
from charcot_gym.world.terminology import Coding, Terminology

FhirResource = dict[str, Any]


def outcome(code: str, message: str) -> FhirResource:
    """Return a structured FHIR error without echoing clinical data."""
    return {
        "resourceType": "OperationOutcome",
        "issue": [{"severity": "error", "code": code, "diagnostics": message}],
    }


class PolicySpec(BaseModel):
    """A dated registered rule and its exact FHIR artifact references."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule: str
    plan: str
    questionnaire: str
    measurement: Coding
    effective_from: date
    effective_through: date | None = None

    @model_validator(mode="after")
    def _valid_period(self) -> Self:
        if self.effective_through is not None and self.effective_through < self.effective_from:
            raise ValueError("Policy effectivity is reversed")
        return self


class PolicyContext(BaseModel):
    """A resolved policy with only the subject and resources needed by its rule."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    spec: PolicySpec
    plan: FhirResource
    questionnaire: FhirResource
    subject: str
    clock: datetime
    evidence: tuple[FhirResource, ...] = ()


def _discover(_inputs: dict[str, Any], context: PolicyContext) -> FhirResource:
    return deepcopy(context.questionnaire)


def _observation_time(observation: FhirResource) -> datetime | None:
    value = observation.get("effectiveDateTime")
    if not isinstance(value, str):
        return None
    try:
        at = datetime.fromisoformat(value)
    except ValueError:
        return None
    return at if at.utcoffset() is not None else None


def _collect(_inputs: dict[str, Any], context: PolicyContext) -> FhirResource:
    observations = [
        (at, observation)
        for observation in context.evidence
        if observation.get("resourceType") == "Observation"
        and observation.get("subject", {}).get("reference") == context.subject
        and observation.get("status") == "final"
        and any(
            tuple(code.get(field) for field in ("system", "version", "code"))
            == context.spec.measurement.key
            for code in observation.get("code", {}).get("coding", [])
        )
        and type((observation.get("valueQuantity") or {}).get("value")) in (int, float)
        and (at := _observation_time(observation)) is not None
        and at <= context.clock
    ]
    if not observations:
        return outcome("not-found", "Required evidence is unavailable")
    _, measurement = max(observations, key=lambda item: item[0])
    return {
        "resourceType": "QuestionnaireResponse",
        "status": "completed",
        "questionnaire": context.spec.questionnaire,
        "subject": {"reference": context.subject},
        "authored": context.clock.isoformat(),
        "item": [
            {
                "linkId": context.questionnaire["item"][0]["linkId"],
                "answer": [{"valueQuantity": deepcopy(measurement["valueQuantity"])}],
            }
        ],
    }


def _matches_measurement(response: FhirResource, collected: FhirResource) -> bool:
    items = response.get("item") or []
    if len(items) != 1 or len(answers := items[0].get("answer") or []) != 1:
        return False
    expected = collected["item"][0]
    actual_quantity = answers[0].get("valueQuantity") or {}
    expected_quantity = expected["answer"][0]["valueQuantity"]
    fields: tuple[str, ...] = ("value", "system", "code", "comparator")
    if not (expected_quantity.get("system") and expected_quantity.get("code")):
        fields += ("unit",)
    return (
        items[0].get("linkId") == expected["linkId"]
        and actual_quantity.get("value") is not None
        and all(actual_quantity.get(field) == expected_quantity.get(field) for field in fields)
    )


def _authorize(inputs: dict[str, Any], context: PolicyContext) -> FhirResource:
    claim, response = inputs["claim"], inputs["response"]
    if claim["use"] != "preauthorization" or claim["status"] != "active":
        return outcome("invalid", "Expected an active preauthorization Claim")
    if any(
        resource.get(field, {}).get("reference") != context.subject
        for resource, field in ((claim, "patient"), (response, "subject"))
    ):
        return outcome("forbidden", "The request is outside the authorized subject")
    if (claim.get("insurer") or {}).get("reference") != context.plan["ownedBy"]["reference"]:
        return outcome("invalid", "Claim insurer does not match the policy plan")
    collected = _collect({}, context)
    sufficient = (
        response.get("questionnaire") == context.spec.questionnaire
        and response["status"] == "completed"
        and "item" in collected
        and _matches_measurement(response, collected)
    )
    return {
        "resourceType": "ClaimResponse",
        "status": "active",
        "type": deepcopy(claim["type"]),
        "use": "preauthorization",
        "patient": {"reference": context.subject},
        "created": context.clock.isoformat(),
        "insurer": deepcopy(claim["insurer"]),
        "outcome": "complete",
        "decision": {
            "coding": [
                {
                    "system": "http://hl7.org/fhir/claim-decision",
                    "code": "approved" if sufficient else "denied",
                }
            ],
        },
    }


_Rule = Callable[[dict[str, Any], PolicyContext], FhirResource]
_RULES: dict[str, tuple[dict[str, str], _Rule]] = {
    "discover-requirements": ({}, _discover),
    "collect-evidence": ({}, _collect),
    "authorize": ({"claim": "Claim", "response": "QuestionnaireResponse"}, _authorize),
}


def validate_policy(
    spec: PolicySpec, artifacts: dict[str, FhirResource], terminology: Terminology
) -> None:
    """Reject any unresolved or unsupported policy configuration before execution."""
    if spec.rule not in _RULES:
        raise ValueError("Unknown registered policy")
    plan, form = artifacts.get(spec.plan, {}), artifacts.get(spec.questionnaire, {})
    if plan.get("resourceType") != "InsurancePlan" or form.get("resourceType") != "Questionnaire":
        raise ValueError("Policy references do not resolve to an InsurancePlan and Questionnaire")
    if not plan.get("ownedBy", {}).get("reference"):
        raise ValueError("The InsurancePlan must identify its insurer")
    if len(form.get("item", [])) != 1 or form["item"][0]["type"] != "quantity":
        raise ValueError("The rule requires a Questionnaire with one quantity item")
    terminology.require_code(spec.measurement)


def apply_policy(request: FhirResource, context: PolicyContext) -> FhirResource:
    """Validate Parameters and return a rule result or OperationOutcome."""
    try:
        require_valid_resource(request)
        if request["resourceType"] != "Parameters" or context.clock.utcoffset() is None:
            return outcome("invalid", "Expected Parameters and an explicit policy clock")
        spec = context.spec
        day = context.clock.date()
        if day < spec.effective_from or (spec.effective_through and day > spec.effective_through):
            return outcome("business-rule", "Policy is not effective on the request date")
        if spec.rule not in _RULES:
            return outcome("not-supported", "Policy rule is not registered")
        expected, rule = _RULES[spec.rule]
        inputs: dict[str, Any] = {}
        for parameter in request.get("parameter", []):
            name, value = parameter["name"], parameter.get("resource")
            if (
                name not in expected
                or name in inputs
                or not isinstance(value, dict)
                or (
                    value.get("resourceType") != expected[name]
                    or set(parameter) != {"name", "resource"}
                )
            ):
                return outcome("invalid", "Unexpected policy parameter")
            inputs[name] = value
        if inputs.keys() != expected.keys():
            return outcome("required", "A required policy parameter is missing")
        result = rule(inputs, context)
        require_valid_resource(result)
        return result
    except FHIRValidationError:
        return outcome("structure", "Resource does not match the R5 policy contract")
