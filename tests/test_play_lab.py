from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from charcot_gym import load_tasks
from charcot_gym.play import reference_playthrough, render_html

TASK = next(task for task in load_tasks() if task.id == "clinical-reasoning-public-001")
MARK = 'type="application/json">'


def tool(name: str, arguments: Any, result: Any, place: str) -> dict[str, Any]:
    return {
        "action": {"type": "tool", "name": name, "arguments": arguments},
        "result": result,
        "info": {},
        "place": place,
        "verb": name,
    }


def order(code: str, sent: str, due: str, study: str | None = None) -> dict[str, Any]:
    result = {
        "service_request": f"ServiceRequest/servicerequest-{code}",
        "status": "ordered",
        "result_due": f"2030-01-01T{due}:00Z",
        "clock": f"2030-01-01T{sent}:00Z",
    }
    placed = tool("order_test", {"code": code, "reason": "Synthetic reason."}, result, "bedside")
    return {**placed, "study": study}


def wait(clock: str, *updates: dict[str, Any]) -> dict[str, Any]:
    result = {"clock": f"2030-01-01T{clock}:00Z", "updates": list(updates)}
    return tool("wait", {"minutes": 5}, result, "clock")


def back(code: str, text: str, **extra: Any) -> dict[str, Any]:
    return {"type": "result", "code": code, "at": "2030-01-01T10:30:00Z", "text": text, **extra}


def page_with(frames: list[dict[str, Any]]) -> str:
    """Render a public task's page with its recorded tool frames swapped for synthetic ones."""
    html = render_html([reference_playthrough(TASK)])
    head, rest = html.split(MARK, 1)
    data, tail = rest.split("</script>", 1)
    payload = json.loads(data)
    run = payload["cases"][0]["runs"][0]
    run["frames"] = [run["frames"][0], *frames]
    return head + MARK + json.dumps(payload).replace("</", "<\\/") + "</script>" + tail


@pytest.fixture(scope="module")
def browser() -> Iterator[Any]:
    with sync_playwright() as playwright:
        try:
            chromium = playwright.chromium.launch()
        except PlaywrightError as error:
            pytest.skip(f"Playwright Chromium is unavailable: {error}")
        yield chromium
        chromium.close()


def beats(browser: Any, tmp_path: Path, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Play the frames, draw every beat once, and return the beats the page built."""
    path = tmp_path / "page.html"
    path.write_text(page_with(frames), encoding="utf-8")
    page = browser.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(path.as_uri())
    page.wait_for_function("RUNS.length > 0")
    built = page.evaluate(
        """() => {
          RUNS[0].beats.forEach((beat, n) => { go(n); current.started = -1e6; draw(); });
          return RUNS[0].beats.filter(beat => beat.kind !== "walk" && beat.frame > 0);
        }"""
    )
    page.close()
    assert not errors
    return built


def spoken(built: list[dict[str, Any]]) -> str:
    return " ".join(" ".join(beat.get("lines") or []) for beat in built)


def test_orders_go_out_on_slips_and_come_back_as_sheets(browser: Any, tmp_path: Path) -> None:
    built = beats(
        browser,
        tmp_path,
        [
            order("A-1", "10:00", "10:30"),
            order("B-2", "10:01", "11:00"),
            wait("10:30", back("A-1", "[fact:lab-01] Synthetic finding.")),
        ],
    )

    slips = [beat for beat in built if beat["kind"] == "request"]
    assert [(slip["code"], slip["sent"], slip["stat"]) for slip in slips] == [
        ("A-1", "10:00", False),
        ("B-2", "10:01", False),
    ]
    (sheet,) = [beat for beat in built if beat["kind"] == "report"]
    assert (sheet["code"], sheet["fact"], sheet["at"]) == ("A-1", "lab-01", "10:30")
    assert sheet["lines"] == ["Synthetic finding."]
    assert "Result ready at 11:00." in spoken(built)
    assert "One slip is still out." in spoken(built)
    # An order is a slip, the ride up the tube, then the lab's ticket; a result rides down first.
    kinds = [
        beat["kind"]
        for beat in built
        if beat["kind"] in ("request", "lab_tube", "lab_ticket", "report")
    ]
    assert kinds == ["request", "lab_tube", "lab_ticket"] * 2 + ["lab_tube", "report"]
    tickets = [beat for beat in built if beat["kind"] == "lab_ticket"]
    assert [(ticket["code"], ticket["due"], ticket["out"]) for ticket in tickets] == [
        ("A-1", "10:30", 1),
        ("B-2", "11:00", 2),
    ]
    assert [beat.get("down", False) for beat in built if beat["kind"] == "lab_tube"] == [
        False,
        False,
        True,
    ]


def test_pictures_come_back_as_film_and_rush_orders_are_phoned(
    browser: Any, tmp_path: Path
) -> None:
    built = beats(
        browser,
        tmp_path,
        [
            order("ECG", "10:00", "10:02"),
            wait("10:02", back("ECG", "[fact:ecg] Synthetic strip.", image_ref="images/ecg.png")),
        ],
    )

    assert next(beat for beat in built if beat["kind"] == "request")["stat"] is True
    assert "stat, please!" in spoken(built)
    (film,) = [beat for beat in built if beat["kind"] == "film"]
    assert (film["ref"], film["fact"], film["lines"]) == (
        "images/ecg.png",
        "ecg",
        ["Synthetic strip."],
    )
    assert not [beat for beat in built if beat["kind"] == "report"]


def test_odd_shapes_never_crash_or_invent_fields(browser: Any, tmp_path: Path) -> None:
    built = beats(
        browser,
        tmp_path,
        [
            tool("order_test", "not a mapping", {"error": "Unknown test."}, "bedside"),
            tool("order_test", {"code": ["A", 1], "reason": None}, "queued", "bedside"),
            tool("order_test", {}, {"status": "ordered"}, "bedside"),
            tool("wait", None, {"updates": "none"}, "clock"),
            tool("wait", {}, {"updates": [None, "x", {"type": "result"}]}, "clock"),
            wait("10:30", back("</script>", "<b>Synthetic</b>", image_ref=7)),
        ],
    )

    said = spoken(built)
    assert "It was refused: Unknown test." in said
    assert "queued" in said
    assert "undefined" not in said and "NaN" not in said
    # An answer that is not a record is shown on the ticket as it came, with no slip counted out.
    tickets = [beat for beat in built if beat["kind"] == "lab_ticket"]
    assert [(ticket["lines"], ticket["due"], ticket["out"]) for ticket in tickets] == [
        (["queued"], "", 0),
        (["Status: ordered."], "", 1),
    ]
    assert [beat["kind"] for beat in built].count("report") == 2


def test_a_result_due_while_another_move_passes_time_still_comes_back_as_film(
    browser: Any, tmp_path: Path
) -> None:
    examined = {
        "clock": "2030-01-01T10:05:00Z",
        "findings": "Synthetic finding.",
        "updates": [back("ECG", "[fact:ecg] Synthetic strip.", image_ref="images/ecg.png")],
    }
    built = beats(
        browser,
        tmp_path,
        [
            order("ECG", "10:00", "10:02"),
            tool("examine", {"systems": ["chest"]}, examined, "bedside"),
        ],
    )

    (film,) = [beat for beat in built if beat["kind"] == "film"]
    assert film["ref"] == "images/ecg.png"
    assert "One slip is still out." not in spoken(built)


def test_a_wait_that_brings_a_result_also_tells_what_happened_to_the_patient(
    browser: Any, tmp_path: Path
) -> None:
    worse = {"type": "event", "at": "2030-01-01T10:30:00Z", "text": "The patient is drowsy."}
    built = beats(
        browser,
        tmp_path,
        [order("A-1", "10:00", "10:30"), wait("10:30", back("A-1", "Synthetic finding."), worse)],
    )

    assert [beat for beat in built if beat["kind"] == "report"]
    assert "The patient is drowsy." in spoken(built)


def test_each_kind_of_test_goes_to_its_own_ward_and_comes_back_from_it(
    browser: Any, tmp_path: Path
) -> None:
    built = beats(
        browser,
        tmp_path,
        [
            order("A-1", "10:00", "10:30", "laboratory"),
            order("B-2", "10:01", "10:30", "imaging"),
            order("C-3", "10:02", "10:30", "clinical"),
            order("D-4", "10:03", "10:30", "unheard of"),
            wait(
                "10:30",
                back("C-3", "Synthetic strip.", image_ref="images/ecg.png"),
                back("A-1", "Synthetic finding."),
                back("B-2", "Synthetic picture."),
                back("D-4", "Synthetic answer."),
            ),
        ],
    )

    wards = ["laboratory", "imaging", "clinical", "none"]
    assert [beat["ward"] for beat in built if beat["kind"] == "request"] == wards
    assert [beat["ward"] for beat in built if beat["kind"] == "lab_ticket"] == wards
    came = [(beat["kind"], beat["ward"], beat["code"]) for beat in built if beat.get("down")]
    came += [
        (beat["kind"], beat["ward"], beat["code"])
        for beat in built
        if beat["kind"] in ("film", "report")
    ]
    assert sorted(came) == sorted(
        [
            ("lab_tube", "clinical", "C-3"),
            ("lab_tube", "laboratory", "A-1"),
            ("lab_tube", "imaging", "B-2"),
            ("lab_tube", "none", "D-4"),
            ("film", "clinical", "C-3"),
            ("report", "laboratory", "A-1"),
            ("report", "imaging", "B-2"),
            ("report", "none", "D-4"),
        ]
    )
    said = spoken(built)
    assert "fills in a LAB request slip." in said
    assert "fills in an IMAGING request." in said
    assert "The STUDY machine stops. A result is back!" in said
    assert "still out" not in said


def test_slips_still_out_are_counted_under_the_ward_they_wait_in(
    browser: Any, tmp_path: Path
) -> None:
    built = beats(
        browser,
        tmp_path,
        [
            order("A-1", "10:00", "10:20", "laboratory"),
            order("B-2", "10:01", "10:40", "imaging"),
            order("C-3", "10:02", "10:40", "clinical"),
            wait("10:20", back("A-1", "Synthetic finding.")),
            wait("10:40", back("B-2", "Synthetic picture.")),
        ],
    )

    tickets = [beat for beat in built if beat["kind"] == "lab_ticket"]
    assert [(ticket["ward"], ticket["out"]) for ticket in tickets] == [
        ("laboratory", 1),
        ("imaging", 1),
        ("clinical", 1),
    ]
    trays = [(beat["sign"], beat["out"]) for beat in built if beat.get("over") == "lab"]
    assert trays == [("TEST", 2), ("STUDY", 1)]
