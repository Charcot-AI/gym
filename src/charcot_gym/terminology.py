"""Search the bundled terminology subsets."""

from __future__ import annotations

import json
import re
from datetime import date
from functools import lru_cache
from importlib.resources import files
from typing import Any

LOINC_SYSTEM_URI = "http://loinc.org"
UCUM_SYSTEM_URI = "http://unitsofmeasure.org"
ICD10CM_SYSTEM_URI = "http://hl7.org/fhir/sid/icd-10-cm"
ICD10_SYSTEM_URI = "http://hl7.org/fhir/sid/icd-10"
BR_CID10_SYSTEM_URI = "https://terminologia.saude.gov.br/fhir/CodeSystem/BRCID10"
HCPCS_SYSTEM_URI = "http://www.cms.gov/Medicare/Coding/HCPCSReleaseCodeSets"
HL7_HCPCS_SYSTEM_URI = "http://terminology.hl7.org/CodeSystem/HCPCS"
CONDITION_CLINICAL_SYSTEM_URI = "http://terminology.hl7.org/CodeSystem/condition-clinical"
CONDITION_VERIFICATION_SYSTEM_URI = "http://terminology.hl7.org/CodeSystem/condition-ver-status"
CONDITION_CATEGORY_SYSTEM_URI = "http://terminology.hl7.org/CodeSystem/condition-category"
CLAIM_TYPE_SYSTEM_URI = "http://terminology.hl7.org/CodeSystem/claim-type"
RELATED_CLAIM_SYSTEM_URI = "http://terminology.hl7.org/CodeSystem/ex-relatedclaimrelationship"
OBSERVATION_CATEGORY_SYSTEM_URI = "http://terminology.hl7.org/CodeSystem/observation-category"
V3_ACT_CODE_SYSTEM_URI = "http://terminology.hl7.org/CodeSystem/v3-ActCode"
NDC_SYSTEM_URI = "http://hl7.org/fhir/sid/ndc"

TRASTUZUMAB_PRODUCTS: dict[str, dict[str, Any]] = {
    "J9355": {
        "brand": "Herceptin",
        "generic": "trastuzumab",
        "ndc_150": "50242-132-01",
        "ndc_420": None,
        "source_url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=492dbdb2-077e-4064-bff3-372d6af0a7a2",
    },
    "Q5112": {
        "brand": "Ontruzant",
        "generic": "trastuzumab-dttb",
        "ndc_150": "78206-147-01",
        "ndc_420": "78206-148-01",
        "source_url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=ce2a2492-85e3-4b0a-872a-047f44e4203d",
    },
    "Q5113": {
        "brand": "Herzuma",
        "generic": "trastuzumab-pkrb",
        "ndc_150": "63459-303-43",
        "ndc_420": "63459-305-47",
        "source_url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=ae71c003-883a-4cd8-ad50-e8cc9a54e971",
    },
    "Q5114": {
        "brand": "Ogivri",
        "generic": "trastuzumab-dkst",
        "ndc_150": "83257-001-11",
        "ndc_420": "83257-003-01",
        "source_url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=b6465b44-a6dd-f99c-d009-6851cf05169c",
    },
    "Q5116": {
        "brand": "Trazimera",
        "generic": "trastuzumab-qyyp",
        "ndc_150": "0069-0308-01",
        "ndc_420": "0069-0305-01",
        "source_url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=b9c5e894-27d2-4245-a653-df986fed3c56",
    },
    "Q5117": {
        "brand": "Kanjinti",
        "generic": "trastuzumab-anns",
        "ndc_150": "55513-141-01",
        "ndc_420": "55513-132-01",
        "source_url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=9a94f5b2-b84e-4987-8ea1-c4346db5a5fa",
    },
}

CLAIM_STATUS_ACTIVE = "active"
CLAIM_TYPE_PROFESSIONAL = "professional"
CLAIM_USE_VALUES = ("claim", "preauthorization")
RELATED_CLAIM_PRIOR = "prior"
DOCUMENT_STATUS_FINAL = "final"
CONDITION_CLINICAL_ACTIVE = "active"
CONDITION_VERIFICATION_CONFIRMED = "confirmed"
CONDITION_CATEGORY_ENCOUNTER_DIAGNOSIS = "encounter-diagnosis"
INSURANCE_FOCAL = "focal"
ENCOUNTER_CLASS_AMBULATORY = "AMB"

TOKEN_PATTERN = re.compile(r"[\w*]+(?:[-/][\w*]+)*", re.UNICODE)


def terminology_search(system: str, query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Prefer exact and prefix code matches before display and synonym matches."""
    if limit < 1:
        raise ValueError("limit must be a positive integer")
    query_tokens = _tokens(query)
    normalized_query = query.strip().casefold()
    if not normalized_query:
        return []
    entries = [entry for entry in _entries() if entry["system"] == system]
    exact_code_matches = [
        entry for entry in entries if entry["code"].casefold() == normalized_query
    ]
    prefix_code_matches = [
        entry for entry in entries if entry["code"].casefold().startswith(normalized_query)
    ]
    if query_tokens:
        exact_synonym_matches = [
            entry
            for entry in entries
            if any(synonym.casefold() == normalized_query for synonym in entry["synonyms"])
        ]
        text_matches = exact_synonym_matches or [
            entry
            for entry in entries
            if query_tokens <= _tokens(" ".join([entry["display"], *entry["synonyms"]]))
        ]
    else:
        text_matches = []
    matches = []
    seen: set[tuple[str, str]] = set()
    for entry in [*exact_code_matches, *prefix_code_matches, *text_matches]:
        key = (entry["system"], entry["code"])
        if key in seen:
            continue
        seen.add(key)
        matches.append(
            {
                "system": entry["system"],
                "code": entry["code"],
                "display": entry["display"],
                "unit": entry.get("unit", ""),
                "status": _entry_status(entry),
                "termination_date": (
                    date.fromisoformat(entry["termination_date"]).isoformat()
                    if entry.get("termination_date")
                    else None
                ),
            }
        )
    return matches[:limit]


def _entry_status(entry: dict[str, Any]) -> str:
    today = date.today()
    add_date = date.fromisoformat(entry["add_date"]) if entry.get("add_date") else None
    termination_date = (
        date.fromisoformat(entry["termination_date"]) if entry.get("termination_date") else None
    )
    return (
        "active"
        if (add_date is None or add_date <= today)
        and (termination_date is None or today <= termination_date)
        else "inactive"
    )


def hcpcs_is_active_on(code: str, service_date: str) -> bool:
    """Return whether a bundled HCPCS code is active on a service date."""
    try:
        billed_on = date.fromisoformat(service_date)
    except (TypeError, ValueError):
        return False
    for entry in _entries():
        if entry["system"] != HCPCS_SYSTEM_URI:
            continue
        if entry["code"] != code:
            continue
        add_date = date.fromisoformat(entry["add_date"]) if entry.get("add_date") else None
        termination_date = (
            date.fromisoformat(entry["termination_date"]) if entry.get("termination_date") else None
        )
        return (add_date is None or add_date <= billed_on) and (
            termination_date is None or billed_on <= termination_date
        )
    return False


@lru_cache(maxsize=1)
def _entries() -> tuple[dict[str, Any], ...]:
    """Read the bundled subset once per process."""
    data = files("charcot_gym").joinpath("data")
    entries = []
    for filename in (
        "loinc_subset.json",
        "ucum_subset.json",
        "icd10cm_subset.json",
        "icd10_subset.json",
        "hcpcs_subset.json",
    ):
        content = data.joinpath(filename).read_text(encoding="utf-8")
        subset = json.loads(content)
        if not isinstance(subset, list):
            raise ValueError("terminology data must be a list")
        entries.extend(subset)
    return tuple(entries)


def _tokens(value: str) -> set[str]:
    tokens = set()
    for token in TOKEN_PATTERN.findall(value.casefold()):
        tokens.add(token)
        tokens.update(part for part in re.split(r"[-/]+", token) if part)
    return tokens


DOCUMENT_PROMPT_CODE_VALUES = (DOCUMENT_STATUS_FINAL,)
CLINICAL_CODING_PROMPT_CODE_VALUES = (
    CONDITION_CLINICAL_ACTIVE,
    CONDITION_VERIFICATION_CONFIRMED,
    CONDITION_CATEGORY_ENCOUNTER_DIAGNOSIS,
)
CLAIMS_PROMPT_CODE_VALUES = (
    CLAIM_STATUS_ACTIVE,
    CLAIM_TYPE_PROFESSIONAL,
    INSURANCE_FOCAL,
)
CLAIM_FIX_PROMPT_CODE_VALUES = (RELATED_CLAIM_PRIOR,)
DOCUMENT_PROMPT_REQUIRED_URIS = (UCUM_SYSTEM_URI,)
CLINICAL_CODING_PROMPT_REQUIRED_URIS = (ICD10CM_SYSTEM_URI,)
CLAIMS_PROMPT_REQUIRED_URIS = (ICD10CM_SYSTEM_URI, HCPCS_SYSTEM_URI)
CLAIM_FIX_PROMPT_REQUIRED_URIS = (RELATED_CLAIM_SYSTEM_URI,)
