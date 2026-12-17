from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_ehr_web_browser import _require_browser

from charcot_gym import load_tasks
from charcot_gym.play import reference_playthrough, render_html
from charcot_gym.play.frames import Frame, Playthrough
from charcot_gym.play.viewer import scenes

TASKS = {task.id: task for task in load_tasks()}
OPENING = {
    "chief_complaint": "Chest pain for an hour.",
    "context": "Synthetic adult seen in the emergency room.",
    "vital_signs": {"blood_pressure": "90/60 mmHg", "heart_rate": "110 beats/min"},
    "prior_records": [{"id": "prior-1", "description": "An old tracing."}],
    "phase": "triage",
}
# Draws every beat of the first trainer and returns what the bedside screens hold.
BEDSIDE = """() => {
  enter(RUNS[0]);
  const drawn = RUNS[0].beats.map((beat, n) => { go(n); draw(); return beat; });
  return drawn.filter(beat => beat.kind === "bedside").map(beat => ({
    said: beat.lines.join(" "), state: beat.state, note: beat.note || "",
    card: beat.card || null, menu: !!beat.menu, move: beat.move, wait: !!beat.wait,
  }));
}"""


def tool(name: str, arguments: Any, result: Any) -> Frame:
    action = {"type": "tool", "name": name, "arguments": arguments}
    return Frame(action=action, result=result, info={}, done=False)


def encounter(opening: Any, *frames: Frame, family: str = "acute_care") -> Playthrough:
    played = reference_playthrough(TASKS["smoke-precision"])
    return played.model_copy(
        update={
            "task": {**played.task, "family": family},
            "frames": (played.frames[0].model_copy(update={"result": opening}), *frames),
        }
    )


@pytest.fixture
def bedside(tmp_path: Path) -> Iterator[Any]:
    _require_browser()
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 760, "height": 540})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))

        def beats(played: Playthrough) -> list[dict[str, Any]]:
            (tmp_path / "play.html").write_text(render_html([played]), encoding="utf-8")
            page.goto((tmp_path / "play.html").as_uri())
            page.wait_for_function("document.getElementById('hint').textContent", timeout=10_000)
            shown: list[dict[str, Any]] = page.evaluate(BEDSIDE)
            assert errors == []
            return shown

        yield beats
        browser.close()


def test_emergency_room_has_a_bed_to_walk_to() -> None:
    room = scenes()["acute_care"]

    assert room["art"] == "bedside_room"
    assert room["spots"]["bedside"]["name"] == "bed"


def test_case_opens_with_the_patient_and_the_reported_vital_signs(bedside: Any) -> None:
    shown = bedside(encounter(OPENING))

    said = [beat["said"] for beat in shown]
    # The complaint is on the note the leader hands over, not spoken at the bed.
    assert not any("Chest pain" in line for line in said)
    assert "1 prior record is on file." in said
    assert shown[0]["state"] == {"phase": "triage", "vitals": ["BP 90/60", "HR 110"], "over": False}


def test_patient_answers_and_exam_findings_are_shown_with_their_fact(bedside: Any) -> None:
    asked = tool(
        "ask_patient",
        {"question": "Any allergies?", "topics": ["allergies"]},
        {
            "answers": [{"topic": "allergies", "answer": "[fact:hx-1] None known."}],
            "phase": "history",
        },
    )
    examined = tool(
        "examine",
        {"systems": ["skin"]},
        {
            "findings": [{"system": "skin", "finding": "[fact:ex-1] Cool and pale."}],
            "phase": "exam",
        },
    )

    shown = bedside(encounter(OPENING, asked, examined))

    told = {beat["said"]: beat for beat in shown}
    assert told["PATIENT: None known."]["note"] == "hx-1"
    assert told["PATIENT: None known."]["state"]["phase"] == "history"
    assert told["Skin: Cool and pale."]["note"] == "ex-1"
    assert [beat["move"] for beat in shown if beat["menu"]] == [0, 1]
    # Each move is the choice, what was asked, a pause, then the answer, which brings the new phase.
    moves = [beat for beat in shown if beat["move"] is not None]
    assert [(beat["said"], beat["wait"], beat["state"]["phase"]) for beat in moves] == [
        ("What will PROF. OAK do?", False, "triage"),
        ("PROF. OAK: Any allergies?", False, "triage"),
        ("", True, "triage"),
        ("PATIENT: None known.", False, "history"),
        ("What will PROF. OAK do?", False, "history"),
        ("PROF. OAK examines: skin.", False, "history"),
        ("", True, "history"),
        ("Skin: Cool and pale.", False, "exam"),
    ]


def test_intervention_shows_only_the_effect_the_environment_reported(bedside: Any) -> None:
    plain = tool(
        "intervene",
        {"kind": "treat", "code": "X1", "reason": "Give oxygen"},
        {"request": "MedicationRequest/synthetic-1", "phase": "stabilization"},
    )
    fatal = tool(
        "intervene",
        {"kind": "treat", "code": "X2", "reason": "Give the wrong drug"},
        {
            "request": "MedicationRequest/synthetic-2",
            "updates": [{"type": "event", "text": "[fact:collapse] The patient collapsed."}],
            "episode_over": {"reason": "contraindicated_action", "detail": "x2 is contraindicated"},
        },
    )

    shown = bedside(encounter(OPENING, plain, fatal))

    said = [beat["said"] for beat in shown]
    first = said.index("A medication request was written.")
    assert not shown[first]["state"]["over"]
    assert shown[first]["card"] == {"head": "MEDICATION", "rows": ["Request"]}
    assert shown[first - 1]["wait"]
    assert said[first + 1].startswith("What will")
    assert "The patient collapsed." in said
    assert said[-1] == "The encounter is over. x2 is contraindicated"
    assert shown[-1]["state"]["over"]


def test_score_card_reads_the_value_without_a_patient_state(bedside: Any) -> None:
    score = tool(
        "clinical_score",
        {"operation": "calculate", "score": "bmi", "inputs": {"height_cm": 170, "weight_kg": 70}},
        {"score": "bmi", "value": 24.2, "band": "normal", "units": "kg/m2"},
    )

    shown = bedside(encounter(None, score, family="clinical_scores"))

    assert shown[-1]["said"] == "The card reads 24.2 kg/m2: normal."
    assert shown[-1]["card"] == {
        "head": "BMI",
        "rows": ["Height cm 170", "Weight kg 70"],
        "value": "24.2 kg/m2",
        "band": "Normal",
    }
    assert all(beat["state"] == {"phase": "", "vitals": [], "over": False} for beat in shown)


@pytest.mark.parametrize("result", ["refused", 7, None, [], ["a", {"b": 1}], {"answers": "none"}])
def test_unexpected_shapes_are_played_without_breaking_the_page(bedside: Any, result: Any) -> None:
    opening = {"chief_complaint": ["odd"], "vital_signs": "unknown", "phase": 3}
    frames = [
        tool(name, arguments, result)
        for name in ("ask_patient", "examine", "intervene", "clinical_score")
        for arguments in ("text", {"topics": "one", "systems": 4, "inputs": [1], "score": None})
    ]

    shown = bedside(encounter(opening, *frames))

    assert len([beat for beat in shown if beat["menu"]]) == len(frames)
    assert all(beat["state"]["vitals"] == [] for beat in shown)
