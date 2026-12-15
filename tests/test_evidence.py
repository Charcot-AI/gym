import gzip
import hashlib
import json
import re
from importlib.resources import files

import pytest

from charcot_gym import ClinicalEnv, Task, ToolCall, load_tasks, oracle_turns
from charcot_gym.evidence import load_snapshot, search, to_fhir
from charcot_gym.fhir_validation import validate_resource
from charcot_gym.panel import EvidenceObjective

SNAPSHOT = files("charcot_gym") / "data" / "evidence" / "v1"
PANEL = next(
    task
    for task in load_tasks()
    if task.panel is not None
    and any(isinstance(item, EvidenceObjective) for item in task.panel.objectives)
)


def test_snapshot_matches_manifest_and_publication_criteria() -> None:
    raw = (SNAPSHOT / "evidence.jsonl.gz").read_bytes()
    manifest = json.loads((SNAPSHOT / "manifest.json").read_text())
    assert (
        hashlib.sha256(raw).hexdigest()
        == manifest["sha256"]
        == ("cb09264e31889de36025544bb6a71ff0b60917a61736b9f69de3b25a4f8e46c9")
    )
    text = gzip.decompress(raw).decode()
    assert not any(token in text for token in ("evid_", "cit_", "urn:"))
    hosts = set(re.findall(r"\b(?:[a-z0-9-]+\.)+(?:health|com|org|net|io|ai)\b", text.lower()))
    assert hosts <= {"terminology.hl7.org", "csps.com", "www.cochranemsk.org"}
    records = load_snapshot().values()
    assert len(records) == manifest["records"] == 7149
    assert all(record.certainty in {"high", "moderate"} for record in records)
    assert all(record.pmid or record.doi for record in records)
    verdicts = {
        str(value).lower()
        for record in records
        for item in record.appraisal
        for key, value in item.items()
        if "verdict" in key
    }
    assert "fail" not in verdicts


def test_fhir_resources_validate_and_search_is_deterministic() -> None:
    ids = PANEL.panel.evidence
    for item in ids:
        evidence, citation = to_fhir(load_snapshot()[item])
        cites = evidence["relatedArtifact"][0]
        assert cites["resourceReference"]["reference"] == f"Citation/{citation['id']}"
        assert validate_resource(evidence) == validate_resource(citation) == []
    query = load_snapshot()[ids[0]].finding
    results = search(reversed(ids), query, 5)
    assert results == search(ids, query, 5) and results[0]["id"] == ids[0]
    assert len(results) <= 5 and {row["id"] for row in results} <= set(ids)
    with pytest.raises(ValueError, match="limit"):
        search(ids, query, 6)


def _run(task: Task, cite: str) -> tuple[ClinicalEnv, float]:
    env = ClinicalEnv([task])
    env.reset(task.id, seed=task.seed)
    for turn in oracle_turns(task):
        for call in turn:
            resource = call.arguments.get("resource", {})
            for reason in resource.get("reason", []):
                target = reason.get("reference", {})
                if target.get("reference", "").startswith("Evidence/") and cite == "text":
                    resource.setdefault("note", []).append({"text": target.pop("reference")})
                    reason.pop("reference")
            env.step(call)
    return env, env.score()


def test_evidence_is_panel_wide_and_only_references_count() -> None:
    env = ClinicalEnv([PANEL])
    observation = env.reset(PANEL.id, seed=PANEL.seed)
    item = PANEL.panel.evidence[0]
    read = env.step(ToolCall(name="fhir_read", arguments={"resource_type": "Evidence", "id": item}))
    assert read.observation.result["resource"]["id"] == item
    found = env.step(ToolCall(name="evidence_search", arguments={"query": "patients"}))
    assert {row["id"] for row in found.observation.result["results"]} <= set(PANEL.panel.evidence)
    assert "certainty" not in json.dumps(observation.result["events"])
    objectives = [o.event_id for o in PANEL.panel.objectives if isinstance(o, EvidenceObjective)]
    _, cited = _run(PANEL, "reference")
    _, text = _run(PANEL, "text")
    assert cited.value == 1.0
    failed = {check.name for check in text.checks if not check.passed}
    assert failed >= {f"evidence:{event}" for event in objectives}


def test_search_indexes_titles_and_mesh() -> None:
    (top, *_) = search(load_snapshot(), "inhaled corticosteroid withdrawal", 5)
    assert top["id"] == "ev-83eb5dedbc8e8066"
