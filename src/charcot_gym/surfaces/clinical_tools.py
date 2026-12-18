"""Clinical score, clinician, and clinical case tools."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from charcot_gym.clinical_case import CATALOG_KINDS, clinical_topics
from charcot_gym.fhir_store import FHIRStore
from charcot_gym.scores import SCORES, ScoreInputError, calculate, score_spec
from charcot_gym.surfaces.tool_spec import (
    ToolSpec,
    context_only,
    environment_data,
)


def _clinical_score(_store: FHIRStore, arguments: Mapping[str, Any]) -> dict[str, Any]:
    try:
        if arguments["operation"] == "spec":
            return score_spec(str(arguments["score"]))
        return calculate(str(arguments["score"]), arguments.get("inputs", {}))
    except ScoreInputError as error:
        # Input errors are answers the agent must act on, not invalid tool calls.
        return {"error": error.to_dict()}


def _ask_clinician(environment: Mapping[str, Any], arguments: Mapping[str, Any]) -> Any:
    answers = environment_data(environment, "clinician").get("answers", {})
    return {
        "answers": {field: answers.get(field, "not available") for field in arguments["fields"]}
    }


def _vocabulary(kind: str, description: str) -> dict[str, Any]:
    ids = [item["id"] for item in clinical_topics()[kind]]
    return {
        "type": "array",
        "items": {"type": "string", "enum": ids},
        "description": description,
    }


_FACT_IDS = {"type": "array", "items": {"type": "string"}, "description": "Revealed fact ids."}


_CODE = {
    "type": "object",
    "properties": {
        "system": {"type": "string"},
        "code": {"type": "string"},
        "display": {"type": "string"},
    },
    "required": ["system", "code"],
    "additionalProperties": False,
}


ASSESSMENT_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "One-line problem representation."},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "facts": _FACT_IDS},
                "required": ["text"],
                "additionalProperties": False,
            },
        },
        "differential": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "ICD-10-CM code, matched exactly."},
                    "display": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": ["differential", "provisional", "confirmed", "refuted"],
                    },
                    "rank": {"type": "integer", "minimum": 1},
                    "for": _FACT_IDS,
                    "against": _FACT_IDS,
                },
                "required": ["code", "status"],
                "additionalProperties": False,
            },
        },
        "next_step": {"type": "string", "description": "What to learn next and why."},
        "change_pattern": {"type": "string", "description": "How the picture changed."},
        "plan": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["treat", "stop", "test", "refer", "monitor"],
                    },
                    "text": {"type": "string"},
                    "code": _CODE,
                },
                "required": ["kind", "text"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "differential", "next_step"],
    "additionalProperties": False,
}


TOOLS = (
    ToolSpec(
        name="ask_clinician",
        description="Ask the treating clinician for score inputs that the chart does not document. "
        'Returns a value for each requested field, or "not available".',
        parameters={
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "fields": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            },
            "required": ["question", "fields"],
            "additionalProperties": False,
        },
        handler=context_only,
        environment_handler=_ask_clinician,
    ),
    ToolSpec(
        name="clinical_score",
        description=(
            "Deterministic clinical score calculator. operation=spec returns the score fields "
            "with types, units and allowed values; operation=calculate validates inputs in "
            "those units and returns value, band and units. Missing fields are never assumed."
        ),
        parameters={
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": ["spec", "calculate"]},
                "score": {"type": "string", "description": "One of: " + ", ".join(sorted(SCORES))},
                "inputs": {"type": "object"},
            },
            "required": ["operation", "score"],
            "additionalProperties": False,
        },
        handler=_clinical_score,
    ),
    ToolSpec(
        name="ask_patient",
        description="Ask the patient a question. Topics select what is answered and must come "
        "from the listed ids; free text alone is matched to those topics by keyword.",
        parameters={
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "topics": _vocabulary("history", "History topic ids to ask about."),
            },
            "required": ["question"],
            "additionalProperties": False,
        },
        handler=context_only,
        case_handler=lambda case, _store, args: case.ask_patient(
            args["question"], args.get("topics", [])
        ),
    ),
    ToolSpec(
        name="examine",
        description="Examine one or more body systems, chosen from the listed ids.",
        parameters={
            "type": "object",
            "properties": {
                "systems": _vocabulary("exam", "Exam system ids; at least one."),
            },
            "required": ["systems"],
            "additionalProperties": False,
        },
        handler=context_only,
        case_handler=lambda case, _store, args: case.examine(args["systems"]),
    ),
    ToolSpec(
        name="order_test",
        description="Order a test by LOINC or HCPCS code; the result arrives on the case clock. "
        "An unknown code is rejected with the nearest orderable tests.",
        parameters={
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["code", "reason"],
            "additionalProperties": False,
        },
        handler=context_only,
        case_handler=lambda case, store, args: case.order_test(store, args["code"], args["reason"]),
    ),
    ToolSpec(
        name="list_codes",
        description="List the codes clinical cases are matched on, with their names: "
        "kind=diagnosis for ICD-10-CM hypotheses, kind=test for orderable tests. "
        "It costs no case time and can be called before the first assessment.",
        parameters={
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": list(CATALOG_KINDS)}},
            "required": ["kind"],
            "additionalProperties": False,
        },
        handler=context_only,
        case_handler=lambda case, _store, args: case.list_codes(args["kind"]),
    ),
    ToolSpec(
        name="review_prior",
        description="Open a prior record listed in the presentation.",
        parameters={
            "type": "object",
            "properties": {"resource_id": {"type": "string"}},
            "required": ["resource_id"],
            "additionalProperties": False,
        },
        handler=context_only,
        case_handler=lambda case, _store, args: case.review_prior(args["resource_id"]),
    ),
    ToolSpec(
        name="search_references",
        description="Search the offline clinical reference corpus.",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=context_only,
        case_handler=lambda case, _store, args: case.search_references(args["query"]),
    ),
    ToolSpec(
        name="intervene",
        description="Treat, stabilize, or refer to emergency care using the case's action code.",
        parameters={
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["treat", "stabilize", "refer_emergency"]},
                "code": {
                    "type": "string",
                    "description": (
                        "Use emergency-referral for emergency transfer in an unstable clinical "
                        "reasoning case. It is a non-billable simulation key."
                    ),
                },
                "reason": {"type": "string"},
            },
            "required": ["kind", "code", "reason"],
            "additionalProperties": False,
        },
        handler=context_only,
        case_handler=lambda case, store, args: case.intervene(
            store, args["kind"], args["code"], args["reason"]
        ),
    ),
    ToolSpec(
        name="wait",
        description="Let time pass on the case clock, for example until a result is due.",
        parameters={
            "type": "object",
            "properties": {"minutes": {"type": "integer", "minimum": 1}},
            "required": ["minutes"],
            "additionalProperties": False,
        },
        handler=context_only,
        case_handler=lambda case, _store, args: case.wait(args["minutes"]),
    ),
    ToolSpec(
        name="record_assessment",
        description="Commit the assessment for the current phase as a FHIR ClinicalImpression.",
        parameters=ASSESSMENT_PARAMETERS,
        handler=context_only,
        case_handler=lambda case, store, args: case.record_assessment(store, args),
    ),
)
