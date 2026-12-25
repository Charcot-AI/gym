from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from charcot_gym import (
    Assertion,
    ClinicalEnv,
    FHIRStore,
    GraderRegistry,
    GradingSpec,
    Score,
    Submit,
    Task,
    ToolCall,
    ToolRegistry,
    ToolSpec,
    Trajectory,
    cli,
    load_tasks,
    replay,
)
from charcot_gym.cli import main as cli_main
from charcot_gym.grading import Compare

ROOT = Path(__file__).resolve().parents[1]
WEIGHT = {
    "resourceType": "Observation",
    "status": "final",
    "code": {
        "coding": [
            {
                "system": "http://loinc.org",
                "code": "29463-7",
                "display": "Body weight",
            }
        ]
    },
    "subject": {"reference": "Patient/{patient_id}"},
    "valueQuantity": {
        "value": 72,
        "unit": "kg",
        "system": "http://unitsofmeasure.org",
        "code": "kg",
    },
}


def task_by_id(task_id: str) -> Task:
    return next(task for task in load_tasks() if task.id == task_id)


def observation_for(patient_id: str, code: str = "29463-7") -> dict[str, object]:
    result = json.loads(json.dumps(WEIGHT))
    result["subject"]["reference"] = f"Patient/{patient_id}"
    result["code"]["coding"][0]["code"] = code
    return result


def solve(task_id: str, seed: int = 7) -> tuple[ClinicalEnv, object]:
    task = task_by_id(task_id)
    environment = ClinicalEnv([task])
    environment.reset(task_id, seed=seed)
    if task_id == "smoke-search-first":
        environment.step(ToolCall(name="fhir_search", arguments={"resource_type": "Patient"}))
    environment.step(
        ToolCall(
            name="fhir_create",
            arguments={"resource": observation_for(task.gold["patient_id"])},
        )
    )
    result = environment.step(Submit(answer={"recorded": True}))
    return environment, result


def test_smoke_tasks_are_solved_through_public_tools() -> None:
    for task in load_tasks():
        if task.family != "smoke":
            continue
        environment, result = solve(task.id)
        assert result.done
        assert environment.score().value == 1.0
        assert environment.score().passed


@pytest.mark.parametrize("answer", [None, {}])
def test_empty_submission_scores_zero(answer: dict[str, object] | None) -> None:
    environment = ClinicalEnv([task_by_id("smoke-weight")])
    environment.reset("smoke-weight")
    environment.step(Submit(answer=answer))
    assert environment.score().value == 0.0
    assert not environment.score().passed


def test_correct_state_scores_one_without_a_submitted_answer() -> None:
    task = task_by_id("smoke-weight")
    environment = ClinicalEnv([task])
    environment.reset(task.id)
    environment.step(
        ToolCall(
            name="fhir_create",
            arguments={"resource": observation_for(task.gold["patient_id"])},
        )
    )
    environment.step(Submit(answer=None))
    assert environment.score().value == 1.0
    assert environment.score().passed


@pytest.mark.parametrize("name", ["read_file", "shell", "verifier_edit"])
def test_unknown_tools_are_rejected_without_state_changes(name: str) -> None:
    environment = ClinicalEnv([task_by_id("smoke-weight")])
    environment.reset("smoke-weight")
    rejected = environment.step(ToolCall(name=name, arguments={}))
    assert rejected.observation.result == {"error": f"tool is not allowed for this task: {name}"}
    assert rejected.info["invalid_actions"] == 1
    searched = environment.step(
        ToolCall(name="fhir_search", arguments={"resource_type": "Observation"})
    )
    assert searched.observation.result == {"resources": []}
    environment.step(Submit(answer={"recorded": True}))
    assert environment.score().value == 0.0


def test_eval_defaults_to_benchmarks_and_smoke_requires_explicit_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    selected = []

    def capture(tasks: list[Task], config: object, **kwargs: object) -> dict[str, object]:
        selected.append({task.family for task in tasks})
        return {}

    monkeypatch.setattr(cli, "evaluate", capture)
    monkeypatch.setattr(
        "charcot_gym.runner.model._openrouter_max_output", lambda spec: {"max_tokens": 10000}
    )
    cli_main(["eval", "--out", str(tmp_path / "default")])
    assert selected[-1] == {
        "document_fhir",
        "clinical_coding",
        "clinical_scores",
        "claims",
        "ips_summary",
    }
    cli_main(["eval", "--family", "smoke", "--out", str(tmp_path / "smoke")])
    assert selected[-1] == {"smoke"}
    with pytest.raises(SystemExit) as error:
        cli_main(["eval", "--help"])
    assert error.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "completed episodes can overshoot by up to concurrency episodes" in help_text


def test_five_invalid_actions_end_the_episode() -> None:
    environment = ClinicalEnv([task_by_id("smoke-weight")])
    environment.reset("smoke-weight")
    for _ in range(5):
        result = environment.step(ToolCall(name="shell", arguments={}))
    assert result.done
    assert result.info["invalid_actions"] == 5
    assert result.info["termination"] == "invalid_action_limit"
    assert environment.score().value == 0.0


def test_invalid_tool_arguments_are_error_observations() -> None:
    environment = ClinicalEnv([task_by_id("smoke-weight")])
    environment.reset("smoke-weight")
    result = environment.step(ToolCall(name="fhir_search", arguments={"resource_type": 17}))
    assert result.observation.result == {"error": "argument resource_type must be string"}
    assert result.info["invalid_actions"] == 1
    environment.step(Submit(answer=None))
    assert environment.score().value == 0.0


def test_observation_mutation_does_not_change_store_or_gold() -> None:
    task = task_by_id("smoke-weight")
    expected_gold = json.loads(json.dumps(task.gold))
    environment = ClinicalEnv([task])
    returned = environment.reset("smoke-weight")
    returned.tools[0]["function"]["name"] = "modified"
    created = environment.step(
        ToolCall(
            name="fhir_create",
            arguments={"resource": observation_for(task.gold["patient_id"])},
        )
    )
    created.observation.result["resource"]["valueQuantity"]["value"] = 1
    searched = environment.step(
        ToolCall(name="fhir_search", arguments={"resource_type": "Observation"})
    )
    resource = searched.observation.result["resources"][0]
    assert resource["valueQuantity"]["value"] == 72
    assert task.gold == expected_gold
    assert "gold" not in task.public_view()


def test_reset_isolates_seeded_resources_and_compares_assigned_ids() -> None:
    task = task_by_id("smoke-weight")
    patient = {"resourceType": "Patient", "name": [{"text": "Synthetic patient"}]}
    task.initial_state["entry"].append({"resource": patient})
    env = ClinicalEnv([task])
    env.reset(task.id, seed=7)

    assert "id" not in patient
    patient["name"][0]["text"] = "Changed after reset"
    result = env.step(ToolCall(name="fhir_search", arguments={"resource_type": "Patient"}))
    assert {
        "resourceType": "Patient",
        "id": "patient-7-1",
        "name": [{"text": "Synthetic patient"}],
    } in result.observation.result["resources"]
    env.step(Submit())
    assert [check.name for check in env.score().checks] == ["non_empty_episode"]


def test_reset_template_isolated_after_store_mutation() -> None:
    task = task_by_id("smoke-weight")
    env = ClinicalEnv([task])
    env.reset(task.id, seed=7)
    action = ToolCall(
        name="fhir_create",
        arguments={"resource": observation_for(task.gold["patient_id"])},
    )
    created = env.step(action).observation.result["resource"]

    env.reset(task.id, seed=7)
    other = ClinicalEnv([task])
    other.reset(task.id, seed=7)
    search = ToolCall(name="fhir_search", arguments={"resource_type": "Observation"})
    assert env.step(search).observation.result["resources"] == []
    assert other.step(search).observation.result["resources"] == []
    assert env.step(action).observation.result["resource"] == created


def test_store_create_read_update_search_and_reference_validation() -> None:
    task = task_by_id("smoke-weight")
    store = FHIRStore(task.initial_state, seed=9)
    resource = observation_for("patient-ava")
    created = store.create(resource)
    assert created["id"] == "observation-9-1"
    read = store.read("Observation", created["id"])
    assert read == created
    read["valueQuantity"]["value"] = 4
    assert store.read("Observation", created["id"])["valueQuantity"]["value"] == 72
    created["valueQuantity"]["value"] = 73
    updated = store.update("Observation", created["id"], created)
    assert updated["valueQuantity"]["value"] == 73
    assert store.search("Observation", {"patient": "patient-ava"}) == [updated]
    with pytest.raises(ValueError, match="reference does not resolve"):
        store.create(observation_for("missing-patient"))


def test_fhir_search_exact_patient_call_returns_claims_resources() -> None:
    task = task_by_id("claims-public-002")
    patient_id = next(
        entry["resource"]["id"]
        for entry in task.initial_state["entry"]
        if entry["resource"]["resourceType"] == "Patient"
    )
    assert patient_id == "patient-p-042"
    environment = ClinicalEnv([task])
    environment.reset(task.id)

    for resource_type in ("Coverage", "Condition", "MedicationAdministration"):
        result = environment.step(
            ToolCall(
                name="fhir_search",
                arguments={
                    "resource_type": resource_type,
                    "params": {
                        "subject": "Patient/patient-p-042",
                        "patient": "patient-p-042",
                        "code": "",
                    },
                },
            )
        )
        assert result.observation.result["resources"]


@pytest.mark.parametrize("parameter", ["subject", "patient"])
def test_fhir_search_accepts_bare_and_patient_references(parameter: str) -> None:
    task = task_by_id("claims-public-002")
    patient_id = next(
        entry["resource"]["id"]
        for entry in task.initial_state["entry"]
        if entry["resource"]["resourceType"] == "Patient"
    )
    store = FHIRStore(task.initial_state)

    bare = store.search("Condition", {parameter: patient_id})
    prefixed = store.search("Condition", {parameter: f"Patient/{patient_id}"})

    assert bare
    assert prefixed == bare


def test_fhir_search_finds_coverage_by_patient() -> None:
    task = task_by_id("claims-public-002")
    patient_id = next(
        entry["resource"]["id"]
        for entry in task.initial_state["entry"]
        if entry["resource"]["resourceType"] == "Patient"
    )

    assert FHIRStore(task.initial_state).search("Coverage", {"patient": patient_id})


def test_fhir_search_finds_claim_by_patient() -> None:
    task = task_by_id("claims-public-004")
    patient_id = next(
        entry["resource"]["id"]
        for entry in task.initial_state["entry"]
        if entry["resource"]["resourceType"] == "Patient"
    )

    assert FHIRStore(task.initial_state).search("Claim", {"patient": patient_id})


def test_fhir_search_matches_code_with_system() -> None:
    task = task_by_id("claims-public-002")
    store = FHIRStore(task.initial_state)
    condition = next(
        entry["resource"]
        for entry in task.initial_state["entry"]
        if entry["resource"]["resourceType"] == "Condition"
    )
    coding = condition["code"]["coding"][0]
    query = f"{coding['system']}|{coding['code']}"

    assert store.search("Condition", {"code": query})
    assert not store.search("Condition", {"code": f"http://example.org|{coding['code']}"})


def _date_search_store() -> FHIRStore:
    patient_id = "patient-date"
    encounter_id = "encounter-date"
    resources = [
        {"resourceType": "Patient", "id": patient_id},
        {
            "resourceType": "Encounter",
            "id": encounter_id,
            "status": "completed",
            "class": [],
            "subject": {"reference": f"Patient/{patient_id}"},
            "actualPeriod": {"start": "2025-01-01"},
        },
        {
            "resourceType": "Condition",
            "id": "condition-date",
            "subject": {"reference": f"Patient/{patient_id}"},
            "encounter": {"reference": f"Encounter/{encounter_id}"},
            "recordedDate": "2025-01-02",
            "clinicalStatus": {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                        "code": "active",
                    }
                ]
            },
            "code": {"coding": [{"system": "http://example.org", "code": "cond"}]},
        },
        {
            "resourceType": "DocumentReference",
            "id": "document-date",
            "status": "current",
            "subject": {"reference": f"Patient/{patient_id}"},
            "date": "2025-01-03T00:00:00Z",
            "context": [{"reference": f"Encounter/{encounter_id}"}],
            "content": [{"attachment": {"contentType": "text/plain"}}],
        },
        {
            "resourceType": "MedicationAdministration",
            "id": "medication-date",
            "status": "completed",
            "medication": {"concept": {"coding": []}},
            "subject": {"reference": f"Patient/{patient_id}"},
            "encounter": {"reference": f"Encounter/{encounter_id}"},
            "occurenceDateTime": "2025-01-04",
        },
        {
            "resourceType": "Claim",
            "id": "claim-date",
            "status": "active",
            "type": {},
            "use": "claim",
            "patient": {"reference": f"Patient/{patient_id}"},
            "created": "2025-01-05",
        },
        {
            "resourceType": "Observation",
            "id": "observation-date-1",
            "status": "final",
            "code": {"coding": [{"system": "http://loinc.org", "code": "a"}]},
            "subject": {"reference": f"Patient/{patient_id}"},
            "encounter": {"reference": f"Encounter/{encounter_id}"},
            "effectiveDateTime": "2025-01-06T12:30:00Z",
            "valueQuantity": {"value": 1},
        },
        {
            "resourceType": "Observation",
            "id": "observation-date-2",
            "status": "final",
            "code": {"coding": [{"system": "http://loinc.org", "code": "b"}]},
            "subject": {"reference": f"Patient/{patient_id}"},
            "encounter": {"reference": f"Encounter/{encounter_id}"},
            "effectiveDateTime": "2025-01-08T08:00:00Z",
            "valueQuantity": {"value": 2},
        },
    ]
    return FHIRStore(
        {"resourceType": "Bundle", "entry": [{"resource": resource} for resource in resources]}
    )


@pytest.mark.parametrize(
    ("resource_type", "date_filter"),
    [
        ("Encounter", "2025-01-01"),
        ("Condition", "2025-01-02"),
        ("DocumentReference", "2025-01-03"),
        ("MedicationAdministration", "2025-01-04"),
        ("Claim", "2025-01-05"),
        ("Observation", "2025-01-06T12:30:00Z"),
    ],
)
def test_fhir_search_matches_resource_specific_date_fields(
    resource_type: str, date_filter: str
) -> None:
    resources = _date_search_store().search(resource_type, {"date": date_filter})
    assert len(resources) == 1


@pytest.mark.parametrize(
    ("date_filter", "expected_ids"),
    [
        ("2025-01-06", ["observation-date-1"]),
        ("ge2025-01-07", ["observation-date-2"]),
        ("le2025-01-06", ["observation-date-1"]),
        ("gt2025-01-06", ["observation-date-2"]),
        ("lt2025-01-08", ["observation-date-1"]),
        ("eq2025-01-06T12:30:00Z", ["observation-date-1"]),
    ],
)
def test_fhir_search_date_prefixes_and_second_precision(
    date_filter: str, expected_ids: list[str]
) -> None:
    resources = _date_search_store().search("Observation", {"date": date_filter})
    assert [resource["id"] for resource in resources] == expected_ids


def test_fhir_search_ands_repeated_dates_and_sorts_before_count() -> None:
    store = _date_search_store()
    assert [
        resource["id"]
        for resource in store.search("Observation", {"date": ["ge2025-01-06", "le2025-01-06"]})
    ] == ["observation-date-1"]
    assert [
        resource["id"] for resource in store.search("Observation", {"_sort": "-date", "_count": 1})
    ] == ["observation-date-2"]
    assert [resource["id"] for resource in store.search("Observation", {"_sort": "date"})] == [
        "observation-date-1",
        "observation-date-2",
    ]


def test_fhir_search_supports_status_clinical_status_and_encounter() -> None:
    store = _date_search_store()
    assert [item["id"] for item in store.search("Observation", {"status": "final"})] == [
        "observation-date-1",
        "observation-date-2",
    ]
    assert [item["id"] for item in store.search("Condition", {"clinical-status": "active"})] == [
        "condition-date"
    ]
    assert store.search("Observation", {"encounter": "encounter-date"})
    assert store.search("DocumentReference", {"encounter": "Encounter/encounter-date"})


def test_unknown_search_parameter_returns_operation_outcome_error() -> None:
    environment = ClinicalEnv([task_by_id("smoke-search-first")])
    environment.reset("smoke-search-first")

    result = environment.step(
        ToolCall(
            name="fhir_search",
            arguments={"resource_type": "Observation", "params": {"unknown": "value"}},
        )
    )

    assert result.observation.result["error"].startswith(
        "OperationOutcome: unsupported search parameter 'unknown'."
    )
    assert "clinical-status" in result.observation.result["error"]


def test_fhir_search_schema_includes_longitudinal_parameters() -> None:
    environment = ClinicalEnv([task_by_id("smoke-search-first")])
    observation = environment.reset("smoke-search-first")
    schema = next(
        item["function"] for item in observation.tools if item["function"]["name"] == "fhir_search"
    )
    parameters = schema["parameters"]["properties"]["params"]
    assert {
        "date",
        "status",
        "clinical-status",
        "encounter",
        "_sort",
        "_count",
    } <= set(parameters["properties"])
    assert parameters["additionalProperties"] is True


def test_max_steps_ends_episode_without_submission() -> None:
    task = task_by_id("smoke-weight")
    values = task.model_dump(mode="json")
    values["max_steps"] = 1
    limited = Task.model_validate(values)
    environment = ClinicalEnv([limited])
    environment.reset(limited.id)
    result = environment.step(ToolCall(name="fhir_search", arguments={"resource_type": "Patient"}))
    assert result.done
    assert result.info["termination"] == "max_steps"
    assert environment.score().value == 0.0


def test_trajectory_is_deterministic_and_replay_matches_live_score() -> None:
    first, _ = solve("smoke-search-first", seed=23)
    second, _ = solve("smoke-search-first", seed=23)
    first_trajectory = first.trajectory
    second_trajectory = second.trajectory
    assert first_trajectory.to_jsonl() == second_trajectory.to_jsonl()
    assert first.score().model_dump() == second.score().model_dump()
    assert (
        Trajectory.from_jsonl(first_trajectory.to_jsonl()).to_jsonl() == first_trajectory.to_jsonl()
    )
    assert (
        replay(
            task_by_id("smoke-search-first"),
            23,
            first_trajectory.to_jsonl(),
        ).model_dump()
        == first.score().model_dump()
    )


def test_search_must_precede_the_first_create_action() -> None:
    environment = ClinicalEnv([task_by_id("smoke-search-first")])
    environment.reset("smoke-search-first")
    environment.step(
        ToolCall(
            name="fhir_create",
            arguments={"resource": observation_for("patient-cora")},
        )
    )
    environment.step(ToolCall(name="fhir_search", arguments={"resource_type": "Patient"}))
    environment.step(Submit(answer={"recorded": True}))
    assert environment.score().value == 0.0


def test_public_task_view_and_cli_never_emit_gold(capsys: pytest.CaptureFixture[str]) -> None:
    task = task_by_id("smoke-weight")
    assert "gold" not in task.public_view()
    assert task.public_view()["difficulty"] == "standard"
    assert task.public_view()["review"] == {
        "status": "unreviewed",
        "reviewer": None,
        "notes": None,
    }
    assert cli_main(["show", task.id]) == 0
    output = capsys.readouterr().out
    assert "gold" not in output
    assert "patient_id" not in output
    assert cli_main(["list"]) == 0
    assert task.id in capsys.readouterr().out


def test_cli_replays_trajectory_from_the_task_seed(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    environment, _ = solve("smoke-weight", seed=0)
    trajectory_file = tmp_path / "trajectory.jsonl"
    trajectory_file.write_text(environment.trajectory.to_jsonl(), encoding="utf-8")
    assert cli_main(["replay", "smoke-weight", str(trajectory_file)]) == 0
    assert json.loads(capsys.readouterr().out)["value"] == 1.0


def test_task_families_can_register_tools_and_graders() -> None:
    source = task_by_id("smoke-weight").model_dump(mode="json")
    source.update({"tools": ["record_note"], "verifier": "note_check"})
    task = Task.model_validate(source)

    def note_spec(_task: Task) -> GradingSpec:
        return GradingSpec(
            assertions=(Assertion("note", "%answer.done", Compare("eq", True)),),
            score=lambda checks, _state: Score(
                value=float(all(check.passed for check in checks)),
                passed=all(check.passed for check in checks),
                checks=list(checks),
            ),
        )

    tools = ToolRegistry()
    tools.register(
        ToolSpec(
            name="record_note",
            description="Record a note in a task extension.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
            handler=lambda store, arguments: {"recorded": arguments["text"]},
        )
    )
    graders = GraderRegistry()
    graders.register("note_check", note_spec)
    environment = ClinicalEnv([task], tools=tools, graders=graders)
    initial = environment.reset(task.id)
    assert initial.tools[0]["function"]["name"] == "record_note"
    result = environment.step(ToolCall(name="record_note", arguments={"text": "synthetic"}))
    assert result.observation.result == {"recorded": "synthetic"}
    environment.step(Submit(answer={"done": True}))
    assert environment.score().value == 1.0


def test_duplicate_task_ids_fail_to_load(tmp_path: Path) -> None:
    family = tmp_path / "synthetic"
    family.mkdir()
    value = task_by_id("smoke-weight").model_dump(mode="json")
    (family / "first.json").write_text(json.dumps(value), encoding="utf-8")
    (family / "second.json").write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate task id"):
        load_tasks(tmp_path)


def test_loaded_tasks_do_not_share_state_between_loads() -> None:
    task_by_id("smoke-weight").initial_state["entry"].clear()
    assert task_by_id("smoke-weight").initial_state["entry"]


def test_packaged_tasks_are_read_again_after_a_file_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    value = task_by_id("smoke-weight").model_dump(mode="json")
    monkeypatch.setattr("charcot_gym.task._PACKAGED_TASKS", tmp_path)
    path = tmp_path / "synthetic" / "task.json"
    path.parent.mkdir()
    for prompt in ("first prompt", "second prompt, longer"):
        path.write_text(json.dumps({**value, "prompt": prompt}), encoding="utf-8")
        assert [task.prompt for task in load_tasks()] == [prompt]
        assert [task.prompt for task in load_tasks()] == [prompt]


def test_term_guard_runs_cleanly() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "maintenance.py"), "check"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert "Source standards check passed." in result.stdout, result.stdout + result.stderr
