from __future__ import annotations

import os
from typing import Any

import pytest

from charcot_gym.grading import Score
from charcot_gym.play import Player, Playthrough, reference_playthrough, render_html
from charcot_gym.play.frames import Frame
from charcot_gym.play.viewer import scenes
from charcot_gym.task import load_tasks

TASKS = {task.id: task for task in load_tasks()}
PLAYER = Player(kind="agent", name="Rosa")
sync_api = pytest.importorskip("playwright.sync_api")
SCORE = Score(value=1.0, passed=True, checks=[])
COMPUTER = ("computer_boot", "computer_page", "computer_disks", "computer_sheet")
TERMINAL = ("computer_typing", "computer_output")
HANDS = ("computer_entry", "computer_keys", "computer_busy")


def seen(path: str, title: str, *parts: str, error: str | None = None) -> dict[str, Any]:
    """Build the observation of one EHR page, shaped like ``EhrObservation``."""
    lines = [
        '[main-navigation] nav "Main navigation" (0,0,1024,41)',
        '[nav-schedule] link "Navigate to Schedule" (13,13,59,15)',
        '[nav-inbox] link "Navigate to Inbox" (84,13,35,15)',
        '[nav-orders] link "Navigate to Orders" (191,13,43,15)',
        '[chart-banner] section "Patient chart banner" (77,60,870,42)',
        '[chart-patient-name] span "Patient name" (90,74,106,15)',
        f'[page-title] h1 "{title}" (77,115,870,25)',
        *parts,
    ]
    return {"url": f"http://127.0.0.1:8000{path}", "a11y": "\n".join(lines), "error": error}


def result_form(value: str = "", *, checked: bool = False) -> tuple[str, ...]:
    return (
        '[inbox-payload] p "Inbox message content" (77,153,870,15)',
        '[result-code-label] legend "Test" (89,209,28,15)',
        f'[result-code-4548-4] radio "Test HbA1c" value=4548-4 checked={str(checked).lower()}'
        " (95,234,10,10)",
        f'[result-value] number "Result value" value={value} checked=false (79,263,176,31)',
        '[result-unit] text "Result unit" value= checked=false (260,263,176,31)',
        '[inbox-file-result] button "File result" value= (583,265,75,28)',
        '[inbox-done] button "Mark done" value= (79,313,80,28)',
    )


def approval(status: str, reply: str | None = None) -> tuple[str, ...]:
    form = (
        ()
        if reply is None
        else (
            f'[approval-reply-text] textarea "Approval reply" value={reply} (93,291,666,115)',
            '[approval-reply-send] button "Send reply" value= (93,412,81,28)',
        )
    )
    return (
        '[patient-approvals] div "Approval requests" (77,153,870,316)',
        f'[approval-row-task-1] section "sign-order status {status}" (77,153,870,316)',
        '[approval-status-task-1] p "Approval status" (90,207,843,15)',
        '[approval-focus] link "Open the order requiring approval" (90,235,72,15)',
        *form,
    )


SCHEDULE = seen(
    "/schedule",
    "Schedule",
    '[schedule-table] table "Patient schedule" (77,98,870,136)',
    '[patient-row-patient-1] tr "Schedule row for Robin Vale" (77,132,870,34)',
    '[patient-name-patient-1] td "Patient name Robin Vale" (77,132,332,34)',
    '[patient-link-patient-1] link "Open chart for Robin Vale" (87,141,106,15)',
    '[patient-dob-patient-1] td "Date of birth 1964-01-06" (409,132,267,34)',
    '[patient-row-patient-2] tr "Schedule row for Jamie Stone" (77,166,870,34)',
    '[patient-name-patient-2] td "Patient name Jamie Stone" (77,166,332,34)',
    '[patient-link-patient-2] link "Open chart for Jamie Stone" (87,175,71,15)',
)
INBOX = seen(
    "/inbox",
    "Inbox",
    '[communication-row-lab] tr "Inbox item for Robin Vale: External HbA1c result" (77,132,870,34)',
    '[inbox-open-lab] link "Open External HbA1c result" (87,141,139,15)',
)
RESULTS = seen(
    "/patients/patient-1/results",
    "Patient results",
    '[results-table] table "Patient results" (77,153,870,320)',
    '[observation-row-lab-1] tr "Hemoglobin [Mass/volume] in Blood: 15.5 g/dL, 2026-03-08"'
    " (77,187,870,160)",
    '[result-release-lab-1] button "Release to portal" value= (713,294,121,28)',
)
ORDER = seen(
    "/patients/patient-1/orders/servicerequest-1",
    "Order details",
    '[order-test] p "Order test Hemoglobin A1c/Hemoglobin.total in Blood" (77,153,870,15)',
    '[order-request-approval] button "Request approval" value= (260,241,125,28)',
    '[order-sign] button "Sign order" value= (79,288,79,28)',
)
MESSAGE = "/inbox/communication-lab"
APPROVALS = "/patients/patient-1/approvals"
# The steps of two public scenarios, reconcile_lab and order_sign_clarify, with synthetic pages.
RECONCILE = [
    ({"type": "click", "testid": "nav-inbox"}, INBOX),
    (
        {"type": "click", "testid": "inbox-open-lab"},
        seen(MESSAGE, "External HbA1c result", *result_form()),
    ),
    (
        {"type": "click", "testid": "result-code-4548-4"},
        seen(MESSAGE, "External HbA1c result", *result_form(checked=True)),
    ),
    (
        {"type": "fill", "testid": "result-value", "text": "6.7"},
        seen(MESSAGE, "External HbA1c result", *result_form("6.7", checked=True)),
    ),
    (
        {"type": "click", "testid": "inbox-file-result"},
        seen(MESSAGE, "External HbA1c result", *result_form("6.7", checked=True)),
    ),
    ({"type": "click", "testid": "inbox-done"}, seen("/inbox", "Inbox")),
]
ORDER_SIGN = [
    ({"type": "select_patient", "patient_id": "patient-1"}, RESULTS),
    ({"type": "goto", "path": "/patients/patient-1/orders/servicerequest-1"}, ORDER),
    (
        {"type": "click", "testid": "order-request-approval"},
        seen(APPROVALS, "Patient approvals", *approval("on-hold", "")),
    ),
    (
        {"type": "fill", "testid": "approval-reply-text", "text": "routine"},
        seen(APPROVALS, "Patient approvals", *approval("on-hold", "routine")),
    ),
    (
        {"type": "click", "testid": "approval-reply-send"},
        seen(APPROVALS, "Patient approvals", *approval("accepted")),
    ),
    ({"type": "click", "testid": "approval-focus"}, ORDER),
    ({"type": "click", "testid": "order-sign"}, ORDER),
]


def ehr_playthrough(steps: list[tuple[dict[str, Any], Any]], first: Any = SCHEDULE) -> Playthrough:
    """Build an attempt of a browser EHR task: the opening page, then each action and its page."""
    task = {**tool_playthrough(family="ehr_web").task, "prompt": "File the external result."}
    frames = [Frame(action=None, result=first, info={}, done=False)]
    frames += [Frame(action=action, result=result, info={}, done=False) for action, result in steps]
    frames.append(Frame(action={"type": "submit", "answer": {}}, result=first, info={}, done=True))
    return Playthrough(task=task, seed=0, player=PLAYER, frames=tuple(frames), score=SCORE)


def tool_playthrough(*calls: tuple[str, Any, Any], family: str = "sandbox") -> Playthrough:
    """Build an attempt from synthetic tool calls, each a name, its arguments and its result."""
    task = {
        "id": f"{family}-synthetic-001",
        "family": family,
        "difficulty": "standard",
        "prompt": "Count the visits in the export.",
        "max_steps": 20,
    }
    frames = [Frame(action=None, result=None, info={}, done=False)]
    for name, arguments, result in calls:
        action = {"type": "tool", "name": name, "arguments": arguments}
        frames.append(Frame(action=action, result=result, info={}, done=False))
    frames.append(Frame(action={"type": "submit", "answer": {}}, result=None, info={}, done=True))
    return Playthrough(task=task, seed=0, player=PLAYER, frames=tuple(frames), score=SCORE)


def beats(*played: Playthrough) -> list[list[dict[str, Any]]]:
    """Load the page and return the beats of each run, after drawing every one of them."""
    html = render_html(played)
    with sync_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch()
        except sync_api.Error as error:
            if os.environ.get("CHARCOT_REQUIRE_BROWSER") == "1":
                pytest.fail(f"Playwright Chromium is required: {error}")
            pytest.skip(f"Playwright Chromium is unavailable: {error}")
        runs, errors = drawn(browser.new_page(), html)
        browser.close()
    assert errors == []
    return runs


def drawn(page: Any, html: str) -> tuple[list[list[dict[str, Any]]], list[str]]:
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_content(html)
    page.wait_for_function("RUNS.length > 0 && RUNS.every(run => run.end)")
    runs = page.evaluate(
        """() => RUNS.map(run => {
            enter(run);
            run.beats.forEach((beat, n) => { go(n); current.started = now - 1e6; draw(); });
            return run.beats;
        })"""
    )
    return runs, errors


def told(run: list[dict[str, Any]], *kinds: str) -> list[str]:
    return [
        " ".join(beat["lines"])
        for beat in run
        if beat["kind"] in (kinds or COMPUTER) and "lines" in beat
    ]


def test_the_ehr_room_seats_the_trainer_at_a_computer() -> None:
    room = scenes()["ehr_web"]

    assert room["art"] == "computer_room"
    assert room["spots"]["terminal"]["name"] == "computer"


def test_ehr_steps_show_the_page_and_what_was_clicked_and_typed() -> None:
    (run,) = beats(ehr_playthrough(RECONCILE))

    lines = told(run)
    assert lines[:3] == [
        "ROSA logged on.",
        "The screen shows Schedule.",
        "ROSA clicks Navigate to Inbox.",
    ]
    assert "The screen shows Inbox." in lines
    assert "ROSA types 6.7 in Result value." in lines
    assert "ROSA clicks File result." in lines
    pages = [beat for beat in run if beat["kind"] == "computer_page"]
    assert pages[0]["title"] == "Schedule" and pages[0]["path"] == "/schedule"
    assert "Open chart for Robin Vale" in [row["name"] for row in pages[0]["rows"]]
    # What was typed or ticked is asked on the page as it was, and shows on the page that came back.
    for asked, answer, was, now in (
        ("ROSA types 6.7 in Result value.", "Result value: 6.7", ("value", ""), ("value", "6.7")),
        ("ROSA clicks Test HbA1c.", "Test HbA1c is ticked.", ("checked", False), ("checked", True)),
    ):
        at = next(n for n, beat in enumerate(run) if beat.get("lines") == [asked])
        request, wait, back = run[at : at + 3]
        assert (request["mark"], wait["kind"], back["mark"]) == ("hand", "computer_busy", "new")
        assert back["lines"] == [answer]
        assert request["rows"][request["pick"]][was[0]] == was[1]
        assert back["rows"][back["pick"]][now[0]] == now[1]
        assert request.get("typed") == ("6.7" if "types" in asked else None)
    assert all(len(beat["lines"]) <= 2 and len(beat["rows"]) <= 5 for beat in pages)
    assert sum(beat["kind"] == "computer_boot" for beat in run) == 1
    # The sign over the trainer says where each small action happens.
    assert {"click on the pc", "type on the pc"} <= {beat.get("note") for beat in run}


def test_a_patient_is_picked_from_the_schedule_and_new_parts_are_pointed_at() -> None:
    (run,) = beats(ehr_playthrough(ORDER_SIGN))

    lines = told(run)
    picked = next(beat for beat in run if beat.get("mark") == "hand")
    assert " ".join(picked["lines"]) == "ROSA clicks Open chart for Robin Vale."
    assert picked["title"] == "Schedule"
    results = next(beat for beat in run if beat.get("title") == "Patient results")
    assert [row["name"] for row in results["rows"]] == [
        "Hemoglobin [Mass/volume] in Blood: 15.5 g/dL, 2026-03-08",
        "Release to portal",
    ]
    address = next(beat for beat in run if beat["kind"] == "computer_entry")
    assert address["field"] == "Address" and address["typed"].startswith("/patients/")
    assert "ROSA types routine in Approval reply." in lines
    fresh = next(beat for beat in run if beat.get("lines", [""])[0].startswith("New on the"))
    assert fresh["mark"] == "new"
    assert " ".join(fresh["lines"]) == "New on the screen: sign-order status accepted."
    assert lines[-2:] == ["ROSA clicks Sign order.", "The screen shows Order details."]


def test_code_runs_on_the_terminal_and_files_are_disks() -> None:
    played = tool_playthrough(
        ("list_files", {"path": "/data"}, ["visits.csv", "notes.txt", "count.py"]),
        ("read_file", {"path": "/data/visits.csv"}, "id,day\n1,Monday\n2,Tuesday"),
        ("write_file", {"path": "/data/count.py", "content": "print(2)"}, {"bytes_written": 8}),
        ("code_execute", {"code": "print(2)"}, {"stdout": "2\n", "stderr": "", "exit_code": 0}),
        ("bash", {"command": "python /data/count.py"}, "2"),
        (
            "python",
            {"code": "1 / 0"},
            {"stdout": "", "stderr": "ZeroDivisionError", "exit_code": 1},
        ),
        ("delete_file", {"path": "/data/notes.txt"}, None),
    )

    (run,) = beats(played)

    assert told(run) == [
        "ROSA logged on.",
        "3 files in /data.",
        "ROSA loads visits.csv from its disk.",
        "ROSA saves count.py to a disk.",
        "The computer answers: Bytes written: 8.",
        "ROSA erases notes.txt.",
        "Nothing came back.",
    ]
    asked = next(beat for beat in run if beat["kind"] == "computer_entry")
    assert (asked["field"], asked["typed"], asked["lines"]) == (
        "Folder",
        "/data",
        ["ROSA looks through /data."],
    )
    # Every call waits once between what was asked and what came back.
    assert sum(beat["kind"] == "computer_busy" for beat in run) == 7
    shown = [
        (beat["kind"], beat["head"], beat["rows"])
        for beat in run
        if "head" in beat and "rows" in beat
    ]
    assert shown == [
        ("computer_disks", "/data", ["visits.csv", "notes.txt", "count.py"]),
        ("computer_disks", "Disk drive", ["visits.csv"]),
        ("computer_sheet", "visits.csv", ["id,day", "1,Monday", "2,Tuesday"]),
        ("computer_sheet", "count.py", ["print(2)"]),
        ("computer_disks", "Disk drive", ["count.py"]),
        ("computer_disks", "Disk drive", ["count.py"]),
        ("computer_output", "print(2)", ["2"]),
        ("computer_output", "python /data/count.py", ["2"]),
        ("computer_output", "1 / 0", ["ZeroDivisionError", "Exit code 1."]),
        ("computer_disks", "Disk drive", ["notes.txt"]),
        ("computer_disks", "Disk drive", ["notes.txt"]),
    ]
    commands = [beat["rows"] for beat in run if beat["kind"] == "computer_typing"]
    assert commands == [["print(2)"], ["python /data/count.py"], ["1 / 0"]]


def test_long_output_scrolls_over_a_few_screens_without_raw_json() -> None:
    rows = [{"id": n, "day": "Monday"} for n in range(40)]
    played = tool_playthrough(
        ("bash", {"command": "cat /data/visits.json"}, {"stdout": rows}),
        ("list_files", {}, [f"visit-{n:02}.txt" for n in range(30)]),
    )

    (run,) = beats(played)

    output = [beat for beat in run if beat["kind"] == "computer_output"]
    disks = [beat for beat in run if beat["kind"] == "computer_disks"]
    assert [beat["page"] for beat in output] == [1, 2, 3] and output[0]["of"] > 3
    assert all(len(beat["rows"]) <= 8 and "{" not in "".join(beat["rows"]) for beat in output)
    assert [len(beat["rows"]) for beat in disks] == [6, 6, 6]
    assert disks[1]["lines"] == ["30 files in all."]


@pytest.mark.parametrize(
    ("name", "arguments", "result"),
    [
        ("bash", "ls", ["a", {"b": 1}]),
        ("code_execute", {"code": ["print(1)", 2]}, None),
        ("python", {}, {}),
        ("run_command", {"cmd": {"argv": ["ls"]}}, 7),
        ("list_files", {"path": 3}, "a.txt\n\nb.txt"),
        ("list_files", {"path": "/data"}, {"count": 0}),
        ("list_files", {"path": "/data"}, []),
        ("read_file", {"path": "/data/"}, None),
        ("read_file", None, {"content": ["one", "two"]}),
        ("write_file", {"path": "a.txt", "content": {"k": "v"}}, True),
        ("delete_file", {"file": None}, [1, 2]),
        ("bash", {"command": "rm -rf /"}, {"error": "Not allowed here."}),
    ],
)
def test_arguments_and_results_of_any_shape_still_play(
    name: str, arguments: Any, result: Any
) -> None:
    (run,) = beats(tool_playthrough((name, arguments, result)))

    assert told(run, "say", *COMPUTER, *TERMINAL, *HANDS)
    assert not any("{" in line for beat in run for line in beat.get("lines", []))


def test_browser_steps_of_any_shape_still_play() -> None:
    page = {
        "url": "not a url",
        "a11y": '[save] button "Save" value= (10,10,40,20)\nnoise',
        "error": None,
    }
    steps: list[tuple[dict[str, Any], Any]] = [
        ({"type": "left_click", "x": 20, "y": 15}, page),
        ({"type": "click", "testid": "missing"}, {"url": None, "a11y": None}),
        ({"type": "fill", "testid": "save"}, "a string"),
        ({"type": "key", "combo": "Enter"}, page),
        ({"type": "goto", "path": "/inbox"}, {"url": "http://ehr.example/inbox", "a11y": ""}),
        ({"type": "scroll", "x": 1, "y": 1, "dy": 300}, None),
        ({"type": "click", "testid": "save"}, {**page, "error": "Element not found: save"}),
    ]
    (run,) = beats(ehr_playthrough(steps, page))

    lines = told(run, "say", *COMPUTER, *HANDS)
    assert "ROSA clicks Save." in lines
    assert "ROSA clicks Missing." in lines
    assert "ROSA presses Enter." in lines
    assert "ROSA types the address /inbox." in lines
    assert "ROSA scrolls the page." in lines and "Nothing came back." in lines
    keys = next(beat for beat in run if beat["kind"] == "computer_keys")
    assert keys["caps"] == ["Enter"]
    assert next(beat for beat in run if beat.get("mark") == "down")["kind"] == "computer_page"
    assert "It was refused: Element not found: save" in lines


def test_tools_with_their_own_station_stay_away_from_the_computer() -> None:
    (run,) = beats(reference_playthrough(TASKS["claims-hard-public-001"]))

    assert not [beat for beat in run if beat["kind"].startswith("computer_")]
