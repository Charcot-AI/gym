import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from importlib.resources import files
from typing import Any

import pytest

from charcot_gym.domain.actors import ActorEvent, respond
from charcot_gym.domain.policies import apply_policy
from charcot_gym.domain.store import PatientStore
from charcot_gym.env import ClinicalEnv, Submit, ToolCall
from charcot_gym.fhir_store import FHIRStore
from charcot_gym.fhir_validation import require_valid_resource
from charcot_gym.packs.loader import Pack, PackSpec, outpatient_oncology
from charcot_gym.surfaces.document_inbox import InboxDocument, clinical_evidence
from charcot_gym.surfaces.payer_portal import request_authorization, requirements
from charcot_gym.surfaces.tool_spec import ToolSpec
from charcot_gym.task import Task
from charcot_gym.tools import ToolRegistry
from charcot_gym.world.terminology import Coding, Terminology

CLOCK = datetime(2026, 6, 1, 9, tzinfo=UTC)
CUTOFF = CLOCK + timedelta(days=3)
SUBJECT = "Patient/outpatient"
FAMILY = "claims"
LOINC = "http://loinc.org"
VALUE_SET = "https://charcot.ai/gym/ValueSet/oncology-monitoring|1"
PARAMETERS = {"resourceType": "Parameters"}


def _pack_data():
    return json.loads(
        files("charcot_gym").joinpath("data", "packs", "outpatient-oncology.json").read_bytes()
    )


def _compile(data):
    return Pack(PackSpec.model_validate(data))


def _raw_store(pack, seed=71):
    return FHIRStore(pack.world(FAMILY, seed=seed, clock=CLOCK, at=CUTOFF).bundle, seed=seed)


def _issue(resource):
    assert resource["resourceType"] == "OperationOutcome"
    require_valid_resource(resource)
    return resource["issue"][0]["code"]


def _claim():
    return {
        "resourceType": "Claim",
        "status": "active",
        "type": {
            "coding": [
                {
                    "system": "http://terminology.hl7.org/CodeSystem/claim-type",
                    "code": "professional",
                }
            ],
        },
        "use": "preauthorization",
        "patient": {"reference": SUBJECT},
        "created": CUTOFF.isoformat(),
        "insurer": {"reference": "Organization/synthetic-plan"},
        "provider": {"reference": "Organization/oncology-practice"},
        "priority": {"coding": [{"code": "normal"}]},
        "insurance": [
            {
                "sequence": 1,
                "focal": True,
                "coverage": {"reference": "Coverage/outpatient-coverage"},
            },
        ],
    }


@pytest.mark.parametrize("seed", range(12))
def test_world_is_deterministic_across_independent_pack_loads(seed):
    def digest():
        bundle = outpatient_oncology().world(FAMILY, seed=seed, clock=CLOCK, at=CUTOFF).bundle
        return hashlib.sha256(json.dumps(bundle, sort_keys=True).encode()).digest()

    assert digest() == digest()


@pytest.mark.parametrize("limit", [1, 3, 5])
def test_repetition_stops_at_configured_limit_before_dependent_action(limit):
    data = _pack_data()
    repeat = data["pathways"][0]["plan"]["action"][1]
    repeat["extension"][0]["valuePositiveInt"] = limit
    world = _compile(data).world(FAMILY, seed=6, clock=CLOCK, at=CLOCK + timedelta(days=10))
    samples = FHIRStore(world.bundle).search("Observation")
    assert len(samples) == limit + 1
    assert [sample["effectiveDateTime"] for sample in samples[:limit]] == [
        (CLOCK + timedelta(days=day)).isoformat() for day in range(limit)
    ]
    assert samples[-1]["effectiveDateTime"] == samples[-2]["effectiveDateTime"]
    assert samples[-1]["code"]["coding"][0]["code"] == "777-3"


def test_plan_condition_and_export_cutoff_are_independent_of_sampling():
    data = _pack_data()
    action = data["pathways"][0]["plan"]["action"][0]
    action["condition"][0]["expression"]["expression"] = "skipped:monitor-hemoglobin"
    changed = _compile(data).world(FAMILY, seed=31, clock=CLOCK, at=CUTOFF)
    original = outpatient_oncology().world(FAMILY, seed=31, clock=CLOCK, at=CUTOFF)
    assert len(original.bundle["entry"]) == len(changed.bundle["entry"]) + 1
    assert original.bundle["entry"][:-1] == changed.bundle["entry"]
    cutoff = CLOCK + timedelta(hours=23)
    early = outpatient_oncology().world(FAMILY, seed=31, clock=CLOCK, at=cutoff)
    assert len(FHIRStore(early.bundle).search("Observation")) == 1
    assert _raw_store(outpatient_oncology(), seed=32).search("Observation") != FHIRStore(
        original.bundle
    ).search("Observation")


@pytest.mark.parametrize("value", [None, 0, -1, True, "3", 1.5])
def test_recurrent_action_rejects_missing_and_invalid_limits(value):
    data = _pack_data()
    action = data["pathways"][0]["plan"]["action"][1]
    if value is None:
        del action["extension"]
    else:
        action["extension"][0]["valuePositiveInt"] = value
    with pytest.raises(ValueError):
        _compile(data)


@pytest.mark.parametrize("target", ["follow-up", "monitor-hemoglobin", "not-a-step"])
def test_rejects_cycles_and_unresolved_dependency(target):
    data = _pack_data()
    action = data["pathways"][0]["plan"]["action"][1]
    action["relatedAction"] = [{"targetId": target, "relationship": "after-end"}]
    with pytest.raises(ValueError, match=r"cycles|does not resolve"):
        _compile(data)


def test_pack_rejects_an_initial_world_without_a_patient_encounter():
    data = _pack_data()
    entries = data["pathways"][0]["initial_state"]["bundle"]["entry"]
    entries[:] = [entry for entry in entries if entry["resource"]["resourceType"] != "Encounter"]
    with pytest.raises(ValueError, match="exactly one patient and encounter"):
        _compile(data)


@pytest.mark.parametrize(
    ("section", "field", "value", "pattern"),
    [
        ("activity", "kind", "Appointment", "requires a ServiceRequest"),
        (
            "action",
            "definitionCanonical",
            "https://example.org/ActivityDefinition/missing|1",
            "Unknown versioned activity",
        ),
        ("family", "pathway", "missing|1", "unknown pathway"),
        ("family", "actors", {"clinician": "outpatient"}, "actor binding"),
        ("policy", "rule", "external.module.function", "Unknown registered policy"),
        ("policy", "plan", "InsurancePlan/outpatient-plan|unavailable", "do not resolve"),
    ],
)
def test_pack_rejects_unresolved_configurations(section, field, value, pattern):
    data = _pack_data()
    sections = {
        "activity": data["activities"][0],
        "action": data["pathways"][0]["plan"]["action"][0],
        "family": data["families"][FAMILY],
        "policy": data["policies"]["authorization"],
    }
    sections[section][field] = value
    with pytest.raises(ValueError, match=pattern):
        _compile(data)


def test_versioned_terminology_membership_subsumption_and_explicit_mapping():
    source = "https://example.org/CodeSystem/local"
    target = "https://example.org/CodeSystem/alternate"
    map_url = "https://example.org/ConceptMap/local-to-alternate"
    data = [
        {
            "resourceType": "CodeSystem",
            "url": source,
            "version": "1",
            "status": "active",
            "content": "complete",
            "hierarchyMeaning": "is-a",
            "concept": [{"code": "parent", "concept": [{"code": "child"}]}],
        },
        {
            "resourceType": "CodeSystem",
            "url": target,
            "version": "2",
            "status": "active",
            "content": "complete",
            "concept": [{"code": "child"}],
        },
        {
            "resourceType": "ConceptMap",
            "url": map_url,
            "version": "1",
            "status": "active",
            "group": [
                {
                    "source": f"{source}|1",
                    "target": f"{target}|2",
                    "element": [
                        {
                            "code": "child",
                            "target": [{"code": "child", "relationship": "related-to"}],
                        }
                    ],
                }
            ],
        },
    ]
    terminology = Terminology(data)
    parent = Coding(system=source, version="1", code="parent")
    child = Coding(system=source, version="1", code="child")
    alternate = Coding(system=target, version="2", code="child")
    assert terminology.subsumes(parent, child)
    assert not terminology.subsumes(child, parent)
    assert not terminology.subsumes(parent, alternate)
    (mapped,) = terminology.translate(f"{map_url}|1", child)
    assert mapped.target == alternate and mapped.relationship == "related-to"
    pack = outpatient_oncology()
    code = Coding(system=LOINC, version="2.78", code="718-7")
    assert pack.terminology.member_of(VALUE_SET, code)
    assert not pack.terminology.member_of(VALUE_SET, code.model_copy(update={"version": "2.77"}))
    assert not pack.terminology.member_of(VALUE_SET, code.model_copy(update={"system": source}))


@pytest.mark.parametrize("method", ["create", "update"])
def test_strict_surface_writes_return_outcome_and_do_not_mutate(method):
    pack = outpatient_oncology()
    raw = _raw_store(pack)
    store = pack.store(FAMILY, raw, subject=SUBJECT)
    candidate = store.read("Observation", "simulation-1") | {"valueString": "conflicting choice"}
    before = raw.snapshot()
    if method == "create":
        result = store.create(candidate)
    else:
        result = store.update("Observation", "simulation-1", candidate)
    assert _issue(result) == "structure"
    assert raw.snapshot() == before


@pytest.mark.parametrize(
    ("kind", "resource", "shared"),
    [
        (
            "Claim",
            _claim(),
            [
                {"resourceType": "Organization", "id": "synthetic-plan"},
                {"resourceType": "Organization", "id": "oncology-practice"},
            ],
        ),
        (
            "Encounter",
            {
                "resourceType": "Encounter",
                "status": "completed",
                "class": [{"coding": [{"code": "AMB"}]}],
                "subject": {"reference": SUBJECT},
                "participant": [{"actor": {"reference": "PractitionerRole/clinician-role"}}],
                "location": [{"location": {"reference": "Location/clinic"}}],
            },
            [
                {
                    "resourceType": "PractitionerRole",
                    "id": "clinician-role",
                    "practitioner": {"reference": "Practitioner/clinician"},
                },
                {"resourceType": "Practitioner", "id": "clinician"},
                {"resourceType": "Location", "id": "clinic"},
            ],
        ),
        (
            "MedicationStatement",
            {
                "resourceType": "MedicationStatement",
                "status": "recorded",
                "subject": {"reference": SUBJECT},
                "medication": {"reference": {"reference": "Medication/current"}},
                "informationSource": [{"reference": "Practitioner/clinician"}],
            },
            [
                {"resourceType": "Medication", "id": "current"},
                {"resourceType": "Practitioner", "id": "clinician"},
            ],
        ),
    ],
)
def test_resolving_shared_store_references_allow_patient_writes(kind, resource, shared):
    pack = outpatient_oncology()
    bundle = _raw_store(pack).snapshot()
    ids = {(item["resource"]["resourceType"], item["resource"]["id"]) for item in bundle["entry"]}
    bundle["entry"].extend(
        {"resource": item} for item in shared if (item["resourceType"], item["id"]) not in ids
    )
    raw = FHIRStore(bundle)
    store = PatientStore(
        raw, subject=SUBJECT, readable=frozenset({kind, "Coverage"}), writable=frozenset({kind})
    )
    created = store.create(resource)
    assert created["resourceType"] == kind
    assert store.update(kind, created["id"], resource) == created
    for item in shared:
        assert _issue(store.read(item["resourceType"], item["id"])) == "not-found"


def test_claim_insurer_rejects_resolving_wrong_reference_types():
    pack = outpatient_oncology()
    bundle = _raw_store(pack).snapshot()
    bundle["entry"].append({"resource": {"resourceType": "Practitioner", "id": "clinician"}})
    raw = FHIRStore(bundle)
    store = PatientStore(
        raw,
        subject=SUBJECT,
        readable=frozenset({"Claim", "Coverage"}),
        writable=frozenset({"Claim"}),
        shared_resources=[
            {
                "resourceType": "Questionnaire",
                "url": "https://charcot.ai/gym/Questionnaire/oncology-evidence",
                "version": "1",
            }
        ],
    )
    claim = store.create(_claim())
    assert claim["resourceType"] == "Claim"
    before = raw.snapshot()
    for reference in (
        "Practitioner/clinician",
        "https://charcot.ai/gym/Questionnaire/oncology-evidence|1",
    ):
        candidate = claim | {"insurer": {"reference": reference}}
        assert _issue(store.create(candidate)) in {"invalid", "forbidden"}
        assert _issue(store.update("Claim", claim["id"], candidate)) in {"invalid", "forbidden"}
    assert raw.snapshot() == before


@pytest.mark.parametrize(
    "reference", ["InsurancePlan/outpatient-plan", "Organization/synthetic-plan"]
)
def test_resolving_pack_only_shared_references_allow_patient_writes(reference):
    pack = outpatient_oncology()
    bundle = _raw_store(pack).snapshot()
    bundle["entry"] = [
        entry
        for entry in bundle["entry"]
        if entry["resource"]["resourceType"] not in {"Organization", "Coverage"}
    ]
    raw = FHIRStore(bundle)
    kind, resource_id = reference.split("/")
    with pytest.raises(ValueError, match="resource not found"):
        raw.read(kind, resource_id)
    store = pack.store(FAMILY, raw, subject=SUBJECT)
    candidate = raw.read("Observation", "simulation-1") | {
        "extension": [
            {
                "url": "https://example.org/link",
                "valueReference": {"reference": reference},
            }
        ]
    }
    assert store.create(candidate)["resourceType"] == "Observation"


def test_snapshot_reopens_with_bundle_canonical_reference_without_pack_context():
    pack = outpatient_oncology()
    bundle = _raw_store(pack).snapshot()
    canonical = "https://example.org/maps/local"
    bundle["entry"].append(
        {
            "resource": {
                "resourceType": "ConceptMap",
                "id": "local-map",
                "url": canonical,
                "status": "active",
            }
        }
    )
    raw = FHIRStore(bundle)
    store = pack.store(FAMILY, raw, subject=SUBJECT)
    sample = raw.read("Observation", "simulation-1") | {
        "extension": [
            {"url": "https://example.org/link", "valueReference": {"reference": canonical}}
        ]
    }
    created = store.create(sample)
    assert created["resourceType"] == "Observation"
    snapshot = raw.snapshot()
    reopened = FHIRStore(snapshot)
    assert reopened.snapshot() == snapshot
    assert reopened.update("Observation", created["id"], created) == created
    assert reopened.create(sample)["resourceType"] == "Observation"


def test_snapshot_reopens_with_pack_only_and_bundle_canonical_references():
    pack = outpatient_oncology()
    bundle = _raw_store(pack).snapshot()
    bundle["entry"].append(
        {
            "resource": {
                "resourceType": "ConceptMap",
                "id": "local-map",
                "url": "https://example.org/maps/local",
                "status": "active",
            }
        }
    )
    raw = FHIRStore(bundle)
    store = pack.store(FAMILY, raw, subject=SUBJECT)
    sample = raw.read("Observation", "simulation-1")
    created_observations = []
    for reference in (
        "InsurancePlan/outpatient-plan",
        "https://charcot.ai/gym/Questionnaire/oncology-evidence|1",
        "https://example.org/maps/local",
    ):
        created = store.create(
            sample
            | {
                "extension": [
                    {"url": "https://example.org/link", "valueReference": {"reference": reference}}
                ]
            }
        )
        assert created["resourceType"] == "Observation"
        created_observations.append(created)
    snapshot = raw.snapshot()
    with pytest.raises(ValueError, match="reference does not resolve"):
        FHIRStore(snapshot)
    reopened = pack.open_store(FAMILY, snapshot)
    assert reopened.snapshot() == snapshot
    assert reopened.search("InsurancePlan") == []
    for created in created_observations:
        assert reopened.update("Observation", created["id"], created) == created
    assert reopened.snapshot() == snapshot


@pytest.mark.parametrize("scoped", [False, True])
def test_snapshot_reopens_with_expression_reference_uri(scoped):
    pack = outpatient_oncology()
    raw = _raw_store(pack)
    store = pack.store(FAMILY, raw, subject=SUBJECT) if scoped else raw
    extension = {
        "url": "https://example.org/expression",
        "valueExpression": {
            "language": "text/fhirpath",
            "reference": "https://example.org/external-expression",
        },
    }
    candidate = raw.read("Observation", "simulation-1") | {"extension": [extension]}
    created = store.create(candidate)
    assert created["resourceType"] == "Observation"
    snapshot = raw.snapshot()
    reopened = pack.open_store(FAMILY, snapshot) if scoped else FHIRStore(snapshot)
    assert reopened.snapshot() == snapshot


@pytest.mark.parametrize(
    "reference",
    [
        "Practitioner/missing",
        "Organization/missing",
        "InsurancePlan/missing",
        "https://example.org/Organization/synthetic-plan",
        "https://example.org/Questionnaire/not-in-the-pack|1",
        "https://charcot.ai/gym/Questionnaire/oncology-evidence|unknown",
        "Patient/outside",
        "Coverage/outside-coverage",
    ],
)
def test_unresolved_or_out_of_scope_references_leave_store_unchanged(reference):
    pack = outpatient_oncology()
    bundle = _raw_store(pack).snapshot()
    bundle["entry"] += [
        {"resource": {"resourceType": "Patient", "id": "outside"}},
        {
            "resource": {
                "resourceType": "Coverage",
                "id": "outside-coverage",
                "status": "active",
                "kind": "insurance",
                "beneficiary": {"reference": "Patient/outside"},
                "insurer": {"reference": "Organization/synthetic-plan"},
            }
        },
    ]
    raw = FHIRStore(bundle)
    store = pack.store(FAMILY, raw, subject=SUBJECT)
    candidate = raw.read("Observation", "simulation-1") | {
        "extension": [
            {
                "url": "https://example.org/link",
                "valueReference": {"reference": reference},
            }
        ]
    }
    before = raw.snapshot()
    assert _issue(store.create(candidate)) == "forbidden"
    assert _issue(store.update("Observation", "simulation-1", candidate)) == "forbidden"
    assert raw.snapshot() == before


@pytest.mark.parametrize("field", ["valueCanonical", "valueReference"])
@pytest.mark.parametrize(
    ("kind", "artifact"),
    [
        ("CodeSystem", "http://loinc.org|2.78"),
        ("ValueSet", VALUE_SET),
        ("ConceptMap", "https://example.org/ConceptMap/local|1"),
        ("PlanDefinition", "https://charcot.ai/gym/PlanDefinition/outpatient-monitoring|1"),
        ("ActivityDefinition", "https://charcot.ai/gym/ActivityDefinition/hemoglobin-sample|1"),
        ("Questionnaire", "https://charcot.ai/gym/Questionnaire/oncology-evidence|1"),
    ],
)
def test_allowlisted_canonical_references_resolve_to_local_artifacts(field, kind, artifact):
    pack = outpatient_oncology()
    bundle = _raw_store(pack).snapshot()
    if kind == "ConceptMap":
        url, version = artifact.split("|")
        bundle["entry"].append(
            {
                "resource": {
                    "resourceType": kind,
                    "id": "local-map",
                    "url": url,
                    "version": version,
                    "status": "active",
                }
            }
        )
    raw = FHIRStore(bundle)
    store = pack.store(FAMILY, raw, subject=SUBJECT)
    value = artifact if field == "valueCanonical" else {"reference": artifact}
    candidate = raw.read("Observation", "simulation-1") | {
        "extension": [
            {
                "url": "https://example.org/link",
                field: value,
            }
        ]
    }
    assert store.create(candidate)["resourceType"] == "Observation"


@pytest.mark.parametrize(
    "reference",
    [
        "https://example.org/StructureDefinition/not-allowed|1",
        "https://charcot.ai/gym/Questionnaire/oncology-evidence|unknown",
    ],
)
def test_unlisted_or_unresolved_typed_canonical_is_rejected(reference):
    pack = outpatient_oncology()
    raw = _raw_store(pack)
    store = pack.store(FAMILY, raw, subject=SUBJECT)
    sample = raw.read("Observation", "simulation-1") | {
        "extension": [
            {
                "url": "https://example.org/link",
                "valueCanonical": reference,
            }
        ]
    }
    assert _issue(store.create(sample)) == "forbidden"


def test_canonical_field_rejects_wrong_artifact_type():
    pack = outpatient_oncology()
    store = pack.store(FAMILY, _raw_store(pack), subject=SUBJECT)
    response = {
        "resourceType": "QuestionnaireResponse",
        "status": "completed",
        "subject": {"reference": SUBJECT},
        "questionnaire": VALUE_SET,
    }
    assert _issue(store.create(response)) == "forbidden"


@pytest.mark.parametrize(
    "profile",
    [
        "http://hl7.org/fhir/StructureDefinition/vitalsigns",
        "http://hl7.org/fhir/uv/ips/StructureDefinition/Observation-results-laboratory-pathology-uv-ips",
    ],
)
def test_profile_declarations_do_not_resolve_or_allow_absolute_references(profile):
    pack = outpatient_oncology()
    raw = _raw_store(pack)
    assert raw.search("StructureDefinition") == []
    store = pack.store(FAMILY, raw, subject=SUBJECT)
    sample = raw.read("Observation", "simulation-1") | {"meta": {"profile": [profile]}}
    created = store.create(sample)
    assert created["meta"]["profile"] == [profile]
    assert store.update("Observation", created["id"], sample) == created
    assert _issue(store.search("StructureDefinition")) == "forbidden"
    sample["performer"] = [{"reference": profile}]
    assert _issue(store.create(sample)) == "forbidden"


@pytest.mark.parametrize(
    ("kind", "fields"),
    [
        ("ActivityDefinition", {}),
        ("CodeSystem", {"content": "complete"}),
        ("ConceptMap", {}),
        ("PlanDefinition", {}),
        ("Questionnaire", {}),
        ("StructureDefinition", {"kind": "resource", "abstract": False, "type": "Observation"}),
        ("ValueSet", {}),
    ],
)
def test_agent_tools_reject_creating_or_updating_loaded_artifacts(kind, fields):
    pack = outpatient_oncology()
    bundle = _raw_store(pack).snapshot()
    artifact = {
        "resourceType": kind,
        "id": "definition",
        "url": f"https://example.org/{kind}/definition",
        "name": "ExampleDefinition",
        "status": "active",
        **fields,
    }
    require_valid_resource(artifact)
    bundle["entry"].append({"resource": artifact})
    task = Task(
        id="clinical-write-scope",
        family=FAMILY,
        split="public",
        version=pack.version,
        prompt="Make only authorized clinical writes.",
        initial_state=bundle,
        tools=("fhir_create", "fhir_update"),
        verifier="claims",
        gold={},
        max_steps=4,
    )
    env = ClinicalEnv([task])
    env.reset(task.id)
    assert env._store is not None
    assert env._store.read(kind, artifact["id"]) == artifact
    candidate = artifact | {"name": "ModifiedDefinition"}
    for name, arguments in (
        ("fhir_create", {"resource": candidate}),
        ("fhir_update", {"resource_type": kind, "id": artifact["id"], "resource": candidate}),
    ):
        result = env.step(ToolCall(name=name, arguments=arguments)).observation.result
        assert _issue(result["operationOutcome"]) == "forbidden"
    scope = pack.store(FAMILY, env._store, subject=SUBJECT)
    assert _issue(scope.create(candidate)) == "forbidden"
    assert env._store.snapshot() == bundle


def test_actor_sees_only_authorized_measurement_and_keeps_no_shared_state():
    pack = outpatient_oncology()
    raw = _raw_store(pack)
    raw.create({"resourceType": "Patient", "id": "ignored"})
    other = raw.search("Patient")[1]["id"]
    assert other != "outpatient"
    sample = raw.read("Observation", "simulation-1")
    raw.create(
        sample
        | {
            "subject": {"reference": f"Patient/{other}"},
            "valueQuantity": {
                "value": 99,
                "system": "http://unitsofmeasure.org",
                "code": "g/dL",
                "unit": "g/dL",
            },
        }
    )
    store = pack.store(FAMILY, raw, subject=SUBJECT)
    assert store.search("Patient", {"_count": 1})["total"] == 1
    assert _issue(store.read("Patient", other)) == "not-found"
    assert (
        _issue(store.create(sample | {"subject": {"reference": f"Patient/{other}"}})) == "forbidden"
    )
    clinician = pack.actor_context(FAMILY, "collect-evidence", store, clock=CUTOFF)
    assert clinician.policy is not None
    assert len(clinician.policy.evidence) == 3
    assert all(item["subject"]["reference"] == SUBJECT for item in clinician.policy.evidence)
    assert (
        _issue(respond(ActorEvent(kind="authorize"), clinician, seed=7, clock=CUTOFF).resource)
        == "forbidden"
    )
    first = clinical_evidence(clinician, seed=7, clock=CUTOFF)
    assert isinstance(first, InboxDocument)
    first.attachment["item"].clear()
    second = clinical_evidence(clinician, seed=7, clock=CUTOFF)
    assert isinstance(second, InboxDocument)
    assert second.attachment["item"]
    patient = pack.actor_context(FAMILY, "ask-patient", store, clock=CUTOFF)
    event = ActorEvent(kind="ask-patient")
    original = respond(event, patient, seed=7, clock=CUTOFF).resource
    respond(event, patient, seed=8, clock=CUTOFF)
    assert respond(event, patient, seed=7, clock=CUTOFF).resource == original
    require_valid_resource(original)
    assert patient.policy is None


def test_evidence_ignores_future_and_imprecisely_dated_measurements():
    pack = outpatient_oncology()
    raw = _raw_store(pack)
    latest = raw.read("Observation", "simulation-3")
    for date in ("2026-06-01", (CUTOFF + timedelta(days=1)).isoformat()):
        raw.create(
            latest
            | {
                "effectiveDateTime": date,
                "valueQuantity": latest["valueQuantity"] | {"value": 42},
            }
        )
    store = pack.store(FAMILY, raw, subject=SUBJECT)
    clinician = pack.actor_context(FAMILY, "collect-evidence", store, clock=CUTOFF)
    document = clinical_evidence(clinician, seed=71, clock=CUTOFF)
    assert isinstance(document, InboxDocument)
    assert document.attachment["item"][0]["answer"][0]["valueQuantity"] == latest["valueQuantity"]


def test_evidence_uses_latest_numeric_measurement():
    pack = outpatient_oncology()
    raw = _raw_store(pack)
    latest = raw.read("Observation", "simulation-3")
    incomplete = deepcopy(latest)
    incomplete["effectiveDateTime"] = (CUTOFF - timedelta(minutes=1)).isoformat()
    del incomplete["valueQuantity"]["value"]
    assert raw.create(incomplete)["resourceType"] == "Observation"

    store = pack.store(FAMILY, raw, subject=SUBJECT)
    clinician = pack.actor_context(FAMILY, "collect-evidence", store, clock=CUTOFF)
    document = clinical_evidence(clinician, seed=71, clock=CUTOFF)
    assert isinstance(document, InboxDocument)
    assert document.attachment["item"][0]["answer"][0]["valueQuantity"] == latest["valueQuantity"]


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("expired", "business-rule"),
        ("not-parameters", "invalid"),
        ("missing", "required"),
        ("invalid-nested-r5", "structure"),
        ("foreign-subject", "forbidden"),
        ("wrong-insurer", "invalid"),
        ("incorrect-evidence", "denied"),
        ("incorrect-unit-code", "denied"),
        ("extension-only-link-id", "denied"),
        ("insurer-display", "approved"),
        ("missing-unit-label", "approved"),
        ("valid", "approved"),
    ],
)
def test_policy_contracts(case, expected):
    pack = outpatient_oncology()
    store = pack.store(FAMILY, _raw_store(pack), subject=SUBJECT)
    clinician = pack.actor_context(FAMILY, "collect-evidence", store, clock=CUTOFF)
    document = clinical_evidence(clinician, seed=71, clock=CUTOFF)
    assert isinstance(document, InboxDocument)
    payer = pack.actor_context(FAMILY, "authorize", store, clock=CUTOFF)
    assert payer.policy is not None
    claim, evidence = _claim(), deepcopy(document.attachment)
    if case == "expired":
        result = apply_policy(
            PARAMETERS,
            payer.policy.model_copy(
                update={
                    "clock": datetime(2028, 1, 1, tzinfo=UTC),
                }
            ),
        )
    elif case == "not-parameters":
        result = apply_policy(claim, payer.policy)
    elif case == "missing":
        result = apply_policy(PARAMETERS, payer.policy)
    else:
        if case == "invalid-nested-r5":
            claim["elementFromAnotherRelease"] = "invalid"
        elif case == "foreign-subject":
            claim["patient"] = {"reference": "Patient/outside"}
        elif case == "wrong-insurer":
            claim["insurer"] = {"reference": "Organization/different"}
        elif case == "incorrect-evidence":
            evidence["item"][0]["answer"][0]["valueQuantity"]["value"] = 99
        elif case == "incorrect-unit-code":
            evidence["item"][0]["answer"][0]["valueQuantity"]["code"] = "mg/dL"
        elif case == "extension-only-link-id":
            item = evidence["item"][0]
            del item["linkId"]
            item["_linkId"] = {
                "extension": [
                    {
                        "url": "http://hl7.org/fhir/StructureDefinition/data-absent-reason",
                        "valueCode": "unknown",
                    }
                ]
            }
        elif case == "insurer-display":
            claim["insurer"]["display"] = "Synthetic plan"
        elif case == "missing-unit-label":
            del evidence["item"][0]["answer"][0]["valueQuantity"]["unit"]
        result = request_authorization(claim, evidence, payer, seed=71, clock=CUTOFF)
    if expected in {"denied", "approved"}:
        require_valid_resource(result)
        assert result["resourceType"] == "ClaimResponse"
        assert result["decision"]["coding"][0]["code"] == expected
    else:
        assert _issue(result) == expected


def test_measurement_transcribed_from_inbox_is_approved():
    pack = outpatient_oncology()
    store = pack.store(FAMILY, _raw_store(pack), subject=SUBJECT)
    clinician = pack.actor_context(FAMILY, "collect-evidence", store, clock=CUTOFF)
    document = clinical_evidence(clinician, seed=71, clock=CUTOFF)
    assert isinstance(document, InboxDocument)
    payer = pack.actor_context(FAMILY, "authorize", store, clock=CUTOFF)
    displayed_value, _ = document.text.removeprefix("Recorded measurement: ").split()
    evidence = deepcopy(document.attachment)
    evidence["item"][0]["answer"][0]["valueQuantity"]["value"] = float(displayed_value)

    result = request_authorization(_claim(), evidence, payer, seed=71, clock=CUTOFF)
    assert result["resourceType"] == "ClaimResponse"
    assert result["decision"]["coding"][0]["code"] == "approved"


def _surface_tools(pack, seed):
    registry = ToolRegistry()

    def fhir_search(raw, args):
        store = pack.store(FAMILY, raw, subject=SUBJECT)
        return store.search("Observation", {"code": args["code"], "_sort": "-date"})

    def inbox_read(raw, _args):
        store = pack.store(FAMILY, raw, subject=SUBJECT)
        actor = pack.actor_context(FAMILY, "collect-evidence", store, clock=CUTOFF)
        document = clinical_evidence(actor, seed=seed, clock=CUTOFF)
        if isinstance(document, InboxDocument):
            return {
                "title": document.title,
                "text": document.text,
                "attachment": document.attachment,
            }
        return document

    def payer_requirements(raw, _args):
        store = pack.store(FAMILY, raw, subject=SUBJECT)
        actor = pack.actor_context(FAMILY, "discover-requirements", store, clock=CUTOFF)
        return requirements(actor, seed=seed, clock=CUTOFF)

    def payer_authorize(raw, args):
        store = pack.store(FAMILY, raw, subject=SUBJECT)
        actor = pack.actor_context(FAMILY, "authorize", store, clock=CUTOFF)
        return request_authorization(
            args["claim"], args["response"], actor, seed=seed, clock=CUTOFF
        )

    def fhir_create(raw, args):
        return pack.store(FAMILY, raw, subject=SUBJECT).create(args["resource"])

    def register(name, handler, **fields):
        registry.register(
            ToolSpec(
                name,
                name,
                {
                    "type": "object",
                    "properties": {key: {"type": value} for key, value in fields.items()},
                    "required": list(fields),
                    "additionalProperties": False,
                },
                handler,
            )
        )

    register("fhir_search", fhir_search, code="string")
    register("inbox_read", inbox_read)
    register("payer_requirements", payer_requirements)
    register("payer_authorize", payer_authorize, claim="object", response="object")
    register("fhir_create", fhir_create, resource="object")
    return registry


def _try_gold_tool(env, name, arguments: Mapping[str, Any] | None = None):
    result = env.step(ToolCall(name=name, arguments=dict(arguments or {})))
    assert result.info["invalid_actions"] == 0
    assert result.observation.result.get("resourceType") != "OperationOutcome"
    return result.observation.result


def test_gold_outpatient_authorization_crosses_three_surfaces():
    seed = 71
    pack = outpatient_oncology()
    config = pack.family(FAMILY)
    assert config.surfaces == {"document_inbox", "fhir_tools", "payer_portal"}
    task = Task(
        id="outpatient-oncology-authorization",
        family=FAMILY,
        split="public",
        version=pack.version,
        prompt="Check the chart and clinician evidence, then request authorization from the payer.",
        initial_state=pack.world(FAMILY, seed=seed, clock=CLOCK, at=CUTOFF).bundle,
        tools=("fhir_search", "payer_requirements", "inbox_read", "payer_authorize", "fhir_create"),
        verifier="claims",
        gold={},
        max_steps=8,
        seed=seed,
    )
    env = ClinicalEnv([task], tools=_surface_tools(pack, seed))
    env.reset(task.id, seed=seed)
    chart = _try_gold_tool(env, "fhir_search", {"code": f"{LOINC}|718-7"})
    form = _try_gold_tool(env, "payer_requirements")
    document = _try_gold_tool(env, "inbox_read")
    evidence = document["attachment"]
    assert evidence["questionnaire"] == f"{form['url']}|{form['version']}"
    assert (
        evidence["item"][0]["answer"][0]["valueQuantity"]
        == chart["entry"][0]["resource"]["valueQuantity"]
    )
    saved = _try_gold_tool(env, "fhir_create", {"resource": evidence})
    assert saved["resourceType"] == "QuestionnaireResponse"
    decision = _try_gold_tool(env, "payer_authorize", {"claim": _claim(), "response": saved})
    actual = decision["decision"]["coding"][0]["code"]
    assert actual == "approved"
    assert env.step(Submit(answer={"decision": actual})).done
    assert len(env.trajectory.entries) == 6
