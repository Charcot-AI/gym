from __future__ import annotations

import copy
from typing import Any

import pytest
from case_report_policies import anchored_actions, reference_actions, run_actions

from charcot_gym import Submit, Task
from charcot_gym.tasks.families.case_reports import (
    case_report_errors,
    load_case_reports,
    public_case_report_tasks,
    scored_provenance,
)
from charcot_gym.tasks.families.clinical_reasoning import (
    case_fingerprint,
    public_clinical_reasoning_hard_tasks,
    public_clinical_reasoning_tasks,
)

BUNDLE = load_case_reports()
TASKS = public_case_report_tasks()


def _first() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    spec = copy.deepcopy(BUNDLE["cases"][0])
    return spec, copy.deepcopy(BUNDLE["sources"][spec["source"]]), copy.deepcopy(BUNDLE["codes"])


def test_every_bundled_case_passes_the_audit() -> None:
    for spec in BUNDLE["cases"]:
        assert case_report_errors(spec, BUNDLE["sources"][spec["source"]], BUNDLE["codes"]) == []


def test_a_quote_that_is_not_in_the_article_fails_the_audit() -> None:
    spec, source, codes = _first()
    spec["facts"][0]["quote"] = "The patient reported a finding the article never mentions."
    assert any("quote not in the source" in e for e in case_report_errors(spec, source, codes))


def test_a_number_the_quote_does_not_give_fails_the_audit() -> None:
    spec, source, codes = _first()
    spec["facts"][0]["text"] += " Measured 987 units."
    assert any("numbers absent" in e for e in case_report_errors(spec, source, codes))


def test_a_restrictive_licence_fails_the_audit() -> None:
    spec, source, codes = _first()
    source["licence"] = "https://creativecommons.org/licenses/by-nc/4.0/"
    assert any("licence" in e for e in case_report_errors(spec, source, codes))


def test_a_code_missing_from_the_official_table_fails_the_audit() -> None:
    spec, source, codes = _first()
    codes = {key: value for key, value in codes.items() if spec["diagnosis"]["code"] not in key}
    assert case_report_errors(spec, source, codes)


def test_a_display_that_differs_from_the_official_table_fails_the_audit() -> None:
    spec, source, codes = _first()
    key = next(key for key in codes if key.endswith("|" + spec["diagnosis"]["code"]))
    codes[key] = codes[key] | {"display": "Another condition"}
    assert case_report_errors(spec, source, codes)


def test_a_plan_step_without_support_fails_the_audit() -> None:
    spec, source, codes = _first()
    spec["plan"][0] = {"kind": "treat", "text": "Start a drug the report never mentions."}
    assert any("plan[0]" in e for e in case_report_errors(spec, source, codes))


def test_tasks_are_deterministic_with_new_unique_ids() -> None:
    assert public_case_report_tasks() == TASKS
    ids = [task["id"] for task in TASKS]
    existing = {
        task["id"]
        for task in public_clinical_reasoning_tasks() + public_clinical_reasoning_hard_tasks()
    }
    assert len(set(ids)) == len(ids) == len(BUNDLE["cases"])
    assert not existing & set(ids)


def test_no_case_shares_its_findings_with_another_public_case() -> None:
    every = public_clinical_reasoning_tasks() + public_clinical_reasoning_hard_tasks() + TASKS
    fingerprints = [case_fingerprint(task) for task in every]
    assert len(set(fingerprints)) == len(fingerprints)


def test_every_scored_field_comes_from_the_report_or_the_evidence() -> None:
    for task in TASKS:
        counts = scored_provenance(task)
        assert counts["synthetic"] == 0, task["id"]
        assert counts["case_report"] > 0


def test_every_task_credits_its_article() -> None:
    for task in TASKS:
        report = task["metadata"]["case_report"]
        assert report["pmcid"].startswith("PMC")
        assert report["doi"]
        assert "creativecommons.org" in report["licence"]
        assert report["pmcid"] in report["citation"]


@pytest.mark.parametrize("raw", TASKS, ids=lambda raw: raw["id"])
def test_the_verifier_separates_the_reference_from_weak_submissions(raw: dict[str, Any]) -> None:
    task = Task.model_validate(raw)
    assert run_actions(task, reference_actions(task)) == (1.0, True)
    assert run_actions(task, [Submit(answer={})]) == (0.0, False)
    value, passed = run_actions(task, anchored_actions(task))
    assert not passed
    assert value < 1.0
