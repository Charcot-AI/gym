"""The filing cabinet, the mail tray and the telephone, played over synthetic frames."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
from base64 import b64encode
from pathlib import Path
from typing import Any

import pytest

import charcot_gym.play
from charcot_gym.play.stage import place, verb
from charcot_gym.play.viewer import scenes

PLAY = Path(charcot_gym.play.__file__).parent
DEVICES = ("chart", "inbox", "payer")

# The helpers a device gets from the page, reduced to what decides the beats; every screen and
# overlay of a beat is drawn once on a canvas that accepts anything.
HARNESS = r"""
const W = 240, H = 160, SHOWN = 3, DATA = {}, DEVICES = [], OVERLAYS = {};
const SCREENS = { letter: () => {} }, TAKES = {};
const anything = new Proxy(function () {}, {
  get: (t, k) => k === Symbol.toPrimitive ? () => "" : anything,
  apply: () => anything,
  set: () => true,
});
const g = anything, IMG = anything, document = { createElement: () => anything };
class Image { set src(v) {} }
const measure = s => String(s).length * 6, clean = s => String(s ?? "");
const wrap = (s, width) => clean(s).split("\n")
  .flatMap(line => line.match(new RegExp(`.{1,${Math.floor(width / 6)}}`, "g")) || [""]);
const fit = (s, width) => clean(s).slice(0, Math.floor(width / 6));
const pagesOf = (lines, per) => Array.from(
  { length: Math.ceil(lines.length / per) || 1 }, (_, i) => lines.slice(i * per, i * per + per));
const label = s => clean(s).replace(/_/g, " ").replace(/^./, c => c.toUpperCase());
const tell = v => v == null ? "None."
  : typeof v === "object" ? "(" + Object.keys(v).length + " things)" : String(v);
const text = () => {}, box = () => {}, person = () => {}, letter = () => {};
const pageMark = () => {}, walk = () => {}, elapsed = () => 9000;
const add = (run, beat) => run.beats.push(beat);
const awaits = (run, extra = {}) => add(run, { kind: "wait", ...extra });
const called = ref => "the " + String(ref).split("/")[0].toLowerCase();
const named = s => String(s).replace(/\b[A-Z][A-Za-z]+\/[\w.-]*[-\d][\w.-]*/g, called);
const say = (run, who, words, extra = {}) => add(run, { kind: "say", who, words, ...extra });
const read = (run, kind, head, body, extra = {}) =>
  pagesOf(wrap(body, 216), 8).slice(0, SHOWN).forEach((lines, n, all) =>
    add(run, { kind, head, lines, page: n + 1, of: all.length, ...extra }));
function device(d) {
  DEVICES.push(d); Object.assign(SCREENS, d.screens); Object.assign(OVERLAYS, d.overlays);
  Object.assign(TAKES, d.takes);
}
__DEVICES__
const run = { name: "TRAINER", beats: [], frames: [], memo: {} };
for (const frame of JSON.parse(require("fs").readFileSync(0, "utf8"))) {
  run.frames.push(frame);
  const given = frame.action.arguments, args = given && typeof given === "object" ? given : {};
  const from = run.beats.length, asked = tell(Object.values(args));
  const call = { args, asked, tool: label(frame.action.name), result: frame.result };
  DEVICES.find(d => d.handles(frame)).play(run, frame, call);
  for (const beat of run.beats.slice(from)) {
    beat.frame = run.frames.length - 1; SCREENS[beat.kind]?.(beat); OVERLAYS[beat.over]?.(beat);
    beat.takes = TAKES[beat.kind]?.(beat) ?? 0;
  }
}
console.log(JSON.stringify(run.beats));
"""


def play(*steps: tuple[str, dict[str, Any], Any]) -> list[dict[str, Any]]:
    """Return the beats the three devices make of tool calls given as (tool, arguments, result)."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to run the devices")
    devices = "\n".join(
        (PLAY / "devices" / f"{name}.js").read_text(encoding="utf-8") for name in DEVICES
    )
    frames = [
        {
            "action": {"type": "tool", "name": tool, "arguments": arguments},
            "result": result,
            "place": place(tool),
            "verb": verb(tool),
        }
        for tool, arguments, result in steps
    ]
    done = subprocess.run(
        [node, "-e", HARNESS.replace("__DEVICES__", devices)],
        input=json.dumps(frames),
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def words(beats: list[dict[str, Any]]) -> str:
    return "\n".join(
        str(part) for beat in beats for part in (beat.get("words", ""), *beat.get("lines", []))
    )


PATIENT = {
    "resourceType": "Patient",
    "id": "p-1",
    "name": [{"given": ["Sam"], "family": "Vale"}],
    "birthDate": "1970-01-02",
    "gender": "female",
}
CONDITION = {
    "resourceType": "Condition",
    "id": "c-1",
    "subject": {"reference": "Patient/p-1"},
    "code": {"coding": [{"code": "I10", "display": "Hypertension"}]},
    "clinicalStatus": {"coding": [{"code": "active"}]},
}
MEDICINE = {
    "resourceType": "MedicationStatement",
    "id": "m-1",
    "subject": {"reference": "Patient/p-1"},
    "medication": {"concept": {"text": "lisinopril 10 mg tablet"}},
}


def observation(n: int, value: float = 5.0, status: str = "final") -> dict[str, Any]:
    return {
        "resourceType": "Observation",
        "id": f"o-{n}",
        "status": status,
        "code": {"text": f"Test {n}"},
        "valueQuantity": {"value": value, "unit": "mg/dL"},
    }


def test_a_patient_folder_opens_as_a_summary_of_what_was_pulled_so_far() -> None:
    beats = play(
        ("fhir_read", {"resource_type": "Patient", "id": "p-1"}, {"resource": PATIENT}),
        ("fhir_search", {"resource_type": "Condition"}, {"resources": [CONDITION]}),
        ("fhir_search", {"resource_type": "MedicationStatement"}, {"resources": [MEDICINE]}),
    )

    first, *_, last = [beat for beat in beats if beat["kind"] == "summary"]
    assert (first["head"], first["born"], first["gender"]) == ("Sam Vale", "1970-01-02", "female")
    assert first["problems"] == [] and first["medicines"] == []
    assert last["problems"] == ["Hypertension (active)"]
    assert last["medicines"] == ["lisinopril 10 mg tablet"]


def test_a_document_read_from_the_cabinet_shows_its_words_not_its_encoding() -> None:
    note = "Clinic note.\nSynthetic patient is well."
    encoded = b64encode(note.encode()).decode()
    document = {
        "resourceType": "DocumentReference",
        "id": "d-1",
        "description": "Clinic note",
        "content": [{"attachment": {"contentType": "text/plain", "data": encoded}}],
    }

    beats = play(
        ("fhir_read", {"resource_type": "DocumentReference", "id": "d-1"}, {"resource": document})
    )

    assert [beat["kind"] for beat in beats] == ["drawer", "drawer", "letter"]
    assert beats[0]["terms"] == ["The documentreference"] and beats[1]["seeking"]
    assert beats[-1]["head"] == "Clinic note"
    assert "Synthetic patient is well." in words(beats) and encoded not in json.dumps(beats)


def test_a_search_with_many_hits_is_paged_through_the_drawer() -> None:
    found = [observation(n) for n in range(30)]

    beats = play(("fhir_search", {"resource_type": "Observation"}, {"resources": found}))

    drawer = [beat for beat in beats if beat["kind"] == "chart" and beat["pick"] == -1]
    assert [(beat["page"], beat["of"]) for beat in drawer] == [(1, 5), (2, 5), (3, 5)]
    assert all(len(beat["entries"]) == 30 for beat in drawer)
    assert next(beat["id"] for beat in beats if beat["kind"] == "entry") == "Test 0"


def test_an_update_shows_only_what_changed_on_a_record_seen_before() -> None:
    beats = play(
        ("fhir_read", {"resource_type": "Observation", "id": "o-1"}, {"resource": observation(1)}),
        (
            "fhir_update",
            {"resource_type": "Observation", "id": "o-1"},
            {"resource": observation(1, 7.5, "corrected")},
        ),
    )

    amended = [beat for beat in beats if beat.get("head") == "AMENDED"]
    assert [line for beat in amended for line in beat["lines"]] == [
        "Status: final",
        "now corrected",
        "Value quantity: 5 mg/dL",
        "now 7.5 mg/dL",
    ]
    assert amended[0]["inks"] == ["faint", "red", "faint", "red"]
    assert [(beat["kind"], beat.get("stamp")) for beat in beats[-2:]] == [
        ("filed", None),
        ("filed", "AMENDED"),
    ]
    assert beats[-1]["note"] == "Observation was amended in ink!"


def test_a_new_record_is_filed_and_an_unseen_one_is_amended_whole() -> None:
    created = play(("fhir_create", {"resource": observation(2)}, {"resource": observation(2)}))
    updated = play(
        ("fhir_update", {"resource_type": "Observation", "id": "o-2"}, {"resource": observation(2)})
    )

    assert created[0]["head"] == "NEW RECORD" and created[0]["value"] == "5 mg/dL"
    assert [(beat["kind"], beat.get("stamp"), beat["takes"] > 0) for beat in created[1:]] == [
        ("filed", None, True),
        ("filed", "FILED", False),
    ]
    assert created[-1]["note"] == "Observation was filed in the cabinet!"
    assert updated[0]["head"] == "AMENDED" and "Status: final" in updated[0]["lines"]


MAIL = [
    {"document_id": "doc-fax", "title": "Visit note", "source": "fax", "received_at": "2025-01-02"},
    {
        "document_id": "doc-lab",
        "title": "Lab report",
        "source": "lab interface",
        "received_at": "2025-01-02",
    },
    {
        "document_id": "doc-payer",
        "title": "Remittance",
        "source": "payer",
        "received_at": "2025-01-03",
    },
    {
        "document_id": "doc-scan",
        "title": "Scanned report",
        "source": "fax",
        "received_at": "2025-01-03",
    },
]


def test_documents_come_on_the_paper_of_their_sender() -> None:
    beats = play(
        ("inbox_list", {}, MAIL),
        ("inbox_get", {"document_id": "doc-fax"}, "Synthetic visit note."),
        (
            "inbox_get",
            {"document_id": "doc-lab"},
            {
                "document_id": "doc-lab",
                "content": "Synthetic result.",
                "attachments": [{"attachment_id": "a-1"}],
            },
        ),
        (
            "inbox_attachment_get",
            {"document_id": "doc-lab", "attachment_id": "a-1"},
            "Synthetic final result.",
        ),
        ("inbox_get", {"document_id": "doc-payer"}, "Synthetic remittance."),
    )

    papers = [
        (beat["kind"], beat["head"], beat["lines"])
        for beat in beats
        if beat["kind"] in {"fax", "printout", "mailed"}
    ]
    assert papers == [
        ("fax", "Visit note", ["Synthetic visit note."]),
        ("printout", "Lab report", ["Synthetic result."]),
        ("printout", "Lab report", ["Synthetic final result."]),
        ("mailed", "Remittance", ["Synthetic remittance."]),
    ]
    picked = [beat["note"] for beat in beats if beat["kind"] == "mail"]
    assert picked == [
        "Any mail?",
        "Any mail?",
        "4 documents in the tray.",
        "By fax. Received 2025-01-02.",
        "By lab interface. Received 2025-01-02.",
        "An attachment.",
        "By payer. Received 2025-01-03.",
    ]
    kinds = [beat["kind"] for beat in beats]
    assert kinds[3:6] == ["mail", "feed", "fax"] and beats[4]["takes"] > 0
    clipped = [beat for beat in beats if beat["kind"] == "clips"]
    assert [(beat["clips"], beat["note"]) for beat in clipped] == [
        (["Attachment"], "1 attachment is clipped to it.")
    ]


def test_scanned_pages_are_put_under_the_magnifier_one_by_one() -> None:
    pages = ["tasks/synthetic/images/one.png", "tasks/synthetic/images/two.png"]

    beats = play(
        ("inbox_list", {}, {"items": MAIL, "next_cursor": "4"}),
        ("inbox_get", {"document_id": "doc-scan"}, {"document_id": "doc-scan", "pages": pages}),
    )

    scans = [beat for beat in beats if beat["kind"] == "scan"]
    assert all(beat["hold"] >= 7500 for beat in scans)
    assert [(beat["src"], beat["page"], beat["of"], beat["head"]) for beat in scans] == [
        (pages[0], 1, 2, "Scanned report"),
        (pages[1], 2, 2, "Scanned report"),
    ]
    assert not [beat for beat in beats if beat["kind"] in {"fax", "printout", "mailed"}]


def test_each_question_to_the_health_plan_is_short_and_answered_in_kind() -> None:
    beats = play(
        (
            "portal_eligibility",
            {"coverage_id": "cov-1"},
            {
                "plan_name": "Synthetic Plan",
                "plan_type": "commercial",
                "active_dates": {"start": "2020-01-01", "end": "2027-12-31"},
            },
        ),
        (
            "portal_prior_auth",
            {"patient_id": "p-1"},
            {
                "authorizations": [
                    {
                        "reference": "PA-1",
                        "status": "active",
                        "authorized_units": 10,
                        "valid_from": "2025-01-01",
                        "valid_to": "2025-12-31",
                    }
                ]
            },
        ),
        (
            "portal_fee_schedule",
            {"code": "J0000", "date_of_service": "2025-02-03"},
            {"price": 1.25, "effective_from": "2025-01-01", "effective_to": "2025-12-31"},
        ),
        ("portal_claim_status", {"claim_id": "claim-1"}, {"status": "denied", "outcome": "error"}),
    )

    assert beats[0]["kind"] == "ring" and beats[0]["takes"] > 0
    assert beats[0]["note"] == "TRAINER dials the HEALTH PLAN\u2026"
    assert [beat.get("words", beat["kind"]) for beat in beats[1:]] == [
        "Is the coverage active?",
        "wait",
        "Synthetic Plan, a commercial plan.",
        "Active 2020-01-01 to 2027-12-31.",
        "Any prior approval for the patient?",
        "wait",
        "PA-1 is active for 10 units.",
        "Valid 2025-01-01 to 2025-12-31.",
        "What is the fee for J0000 on 2025-02-03?",
        "wait",
        "The fee is 1.25.",
        "In effect 2025-01-01 to 2025-12-31.",
        "How is the claim doing?",
        "wait",
        "It is denied.",
        "Outcome: error.",
    ]
    assert {beat["over"] for beat in beats if "words" in beat} == {"phone"}


def test_plan_rules_are_read_as_a_booklet() -> None:
    rules = {
        "healthplan_id": "plan-1",
        "name": "Synthetic Plan",
        "prior_auth_required": ["J0000"],
        "fee_schedule": {"J0000": "1.25", "J0001": "2.50"},
        "coverage_rules": {"J0000": ["Z00.00"]},
        "max_units_per_day": {"default": 10},
        "cms_jw_jz": False,
    }

    kept = play(("healthplan_rules", {"healthplan_id": "plan-1"}, rules))
    spoken = play(
        (
            "portal_plan_rules",
            {"healthplan_id": "plan-1"},
            "Healthplan rules for Synthetic Plan.\nPrior approval is needed for J0000.",
        )
    )

    assert [beat["kind"] for beat in kept[:2]] == ["booklet_cover", "booklet_turn"]
    assert kept[1]["takes"] > 0
    assert [beat["kind"] for beat in spoken[:3]] == ["ring", "say", "booklet_turn"]
    booklet = [beat for beat in kept if beat["kind"] == "booklet"]
    assert [(beat["head"], beat["section"], beat["lines"]) for beat in booklet[:4]] == [
        ("Synthetic Plan", "APPROVAL", ["J0000"]),
        ("Synthetic Plan", "FEES", ["J0000  1.25", "J0001  2.50"]),
        ("Synthetic Plan", "COVERED FOR", ["J0000  Z00.00"]),
        ("Synthetic Plan", "DAILY LIMIT", ["default  10"]),
    ]
    assert "".join(booklet[4]["lines"]) == "Discarded drug amounts reported (JW/JZ): no"
    assert [
        (beat["head"], "".join(beat["lines"])) for beat in spoken if beat["kind"] == "booklet"
    ] == [("Synthetic Plan", "Prior approval is needed for J0000.")]


@pytest.mark.parametrize(
    "result",
    [
        "refused: no such record",
        None,
        7,
        [],
        ["a", 1, None],
        {"resources": "none"},
        {"pages": "none"},
        {"authorizations": [None, "x"]},
    ],
)
def test_no_device_breaks_on_an_answer_of_another_shape(result: Any) -> None:
    tools = [
        "fhir_read",
        "fhir_search",
        "fhir_create",
        "fhir_update",
        "inbox_list",
        "inbox_get",
        "inbox_attachment_get",
    ]
    tools += [
        "healthplan_rules",
        "portal_plan_rules",
        "portal_eligibility",
        "portal_prior_auth",
        "portal_fee_schedule",
        "portal_claim_status",
    ]

    beats = play(
        *[
            (tool, arguments, result)
            for tool in tools
            for arguments in ({}, {"document_id": ["x"], "resource": "none"})
        ]
    )

    assert {beat["frame"] for beat in beats} == set(range(len(tools) * 2))


def test_the_billing_office_and_the_records_room_hold_their_devices() -> None:
    rooms = scenes()

    assert {"chart", "inbox", "payer"} <= set(rooms["claims"]["spots"])
    assert {"chart", "inbox"} <= set(rooms["document_fhir"]["spots"])
    for name in ("claims", "document_fhir"):
        room = rooms[name]
        assert room["art"].startswith("records_")
        width, height = struct.unpack(
            ">II", (PLAY / "art" / f"{room['art']}.png").read_bytes()[16:24]
        )
        assert (width, height) == (len(room["free"][0]) * 16, len(room["free"]) * 16)
        assert all(
            room["free"][y][x] != " " for x, y in (spot["at"] for spot in room["spots"].values())
        )
