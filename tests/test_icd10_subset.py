from __future__ import annotations

import json
from pathlib import Path

from charcot_gym.terminology import ICD10CM_SYSTEM_URI, UCUM_SYSTEM_URI, terminology_search


def test_medication_only_condition_code_is_from_cms_subset() -> None:
    path = Path(__file__).parents[1] / "src" / "charcot_gym" / "data" / "icd10cm_subset.json"
    entries = json.loads(path.read_text(encoding="utf-8"))
    code = next(item for item in entries if item["code"] == "E03.9")
    assert code["billable"] is True
    assert code["display"] == "Hypothyroidism, unspecified"
    assert code["cms_source_url"].startswith("https://www.cms.gov/")


def test_terminology_search_ranks_exact_and_prefix_codes() -> None:
    exact = terminology_search(ICD10CM_SYSTEM_URI, "e11.22")
    assert exact and exact[0]["code"] == "E11.22"

    prefix = terminology_search(ICD10CM_SYSTEM_URI, "E11", limit=100)
    codes = [entry["code"] for entry in prefix]
    assert codes and all(code.startswith("E11") for code in codes)
    assert "E11.22" in codes
    assert len(codes) == len(set(codes))
    assert len(terminology_search(ICD10CM_SYSTEM_URI, "E11", limit=5)) <= 5


def test_terminology_search_matches_ucum_percent_code() -> None:
    matches = terminology_search(UCUM_SYSTEM_URI, "%")

    assert matches and matches[0]["code"] == "%"
    assert terminology_search(UCUM_SYSTEM_URI, "  ") == []
