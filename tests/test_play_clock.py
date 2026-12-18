from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_ehr_web_browser import _require_browser

from charcot_gym import load_tasks
from charcot_gym.play import reference_playthrough, render_html
from charcot_gym.play.frames import Frame

TASKS = {task.id: task for task in load_tasks()}
PANEL = "care_panel-public-001"
CASE = "clinical-reasoning-public-001"


@pytest.fixture
def browser_page() -> Any:
    _require_browser()
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 760, "height": 540})
        page.errors = []
        page.on("pageerror", lambda error: page.errors.append(str(error)))
        yield page
        browser.close()


def tool(name: str, arguments: Any, result: Any, info: dict[str, Any] | None = None) -> Frame:
    action = {"type": "tool", "name": name, "arguments": arguments}
    return Frame(action=action, result=result, info=info or {}, done=False)


def heard(page: Any, tmp_path: Path, task_id: str, *frames: Frame) -> list[str]:
    """Play a case whose recorded moves are the given ones and return every line told."""
    played = reference_playthrough(TASKS[task_id])
    if frames:
        played = played.model_copy(update={"frames": (played.frames[0], *frames)})
    (tmp_path / "play.html").write_text(render_html([played]), encoding="utf-8")
    page.goto((tmp_path / "play.html").as_uri())
    page.wait_for_function("document.getElementById('told').textContent", timeout=10_000)
    page.keyboard.press("p")
    lines: list[str] = []
    still = 0
    # A press either finishes the line being typed or moves on, so the end is several presses long.
    while still < 6:
        page.keyboard.press("z")
        line = page.locator("#told").text_content().strip()
        still = still + 1 if lines and line == lines[-1] else 0
        if not still:
            lines.append(line)
    assert page.errors == []
    return lines


def test_panel_time_comes_from_the_recorded_minute(browser_page: Any, tmp_path: Path) -> None:
    woke = {
        "clock": "2027-07-14T16:00:00+00:00",
        "events": [{"id": "event-02", "at_minutes": 960, "kind": "result", "text": "Sodium 141."}],
    }
    sleep = tool("sleep_until_next_event", {}, woke, {"panel": {"minute": 1441 + 630}})

    lines = heard(browser_page, tmp_path, PANEL, sleep)

    assert "DAY 2 10:31" in lines
    assert not any("16:00" in line for line in lines)
    assert lines.index("DAY 2 10:31") < lines.index("RESULT: Sodium 141.")
    assert any("on-call cot" in line for line in lines)


def test_a_panel_opens_at_the_clock_with_its_first_events(
    browser_page: Any, tmp_path: Path
) -> None:
    lines = heard(browser_page, tmp_path, PANEL)

    assert "JUL 14 10:30" in lines
    assert any(line.startswith("RESULT: New sodium result for Bruno Jansen") for line in lines)
    assert "The roster is empty. Nobody calls." in lines
    assert lines.index("Zzz") < lines.index("The roster is empty. Nobody calls.")


def test_wait_tells_the_new_time_what_arrived_and_what_is_due(
    browser_page: Any, tmp_path: Path
) -> None:
    ordered = {"status": "ordered", "result_due": "2026-10-12T10:30:00Z"}
    update = {"type": "result", "at": "2026-10-12T09:22:00Z", "text": "[fact:lab-k] Potassium 6.4."}
    waited = {"clock": "2026-10-12T09:56:00Z", "phase": "tests", "updates": [update]}

    lines = heard(
        browser_page,
        tmp_path,
        CASE,
        tool("order_test", {"test": "potassium"}, ordered),
        tool("wait", {"minutes": 44}, waited),
        tool("wait", {"minutes": 60}, {"clock": "2026-10-12T10:56:00Z", "updates": []}),
    )

    # The minutes asked for are shown before the time that came back.
    assert lines.index("+44 min") < lines.index("OCT 12 09:56 +44 min Due 10:30 potassium")
    assert "The LAB tube rattles. A result is back!" in lines
    assert "Potassium 6.4." in lines
    # A result that was due before the clock's time is not announced again.
    assert "OCT 12 10:56 +60 min" in lines
    assert "Nothing arrived." in lines


def test_a_scheduled_wake_is_written_on_the_roster(browser_page: Any, tmp_path: Path) -> None:
    wake = {"at": "2027-07-15T08:00:00+00:00", "reason": "Recheck sodium"}
    woke = {
        "clock": "2027-07-15T08:00:00+00:00",
        "events": [{"kind": "scheduled_wake", "text": "Recheck sodium"}],
    }

    lines = heard(
        browser_page,
        tmp_path,
        PANEL,
        tool("schedule_wake", wake, woke, {"panel": {"minute": 700}}),
        tool("schedule_wake", {"at": "soon", "reason": ["a", "b"]}, None, {"panel": {}}),
    )

    assert "JUL 15 08:00 Recheck sodium" in lines
    assert "SCHEDULED WAKE: Recheck sodium" in lines
    assert "soon a, b" in lines


@pytest.mark.parametrize(
    "frame",
    [
        tool("wait", "a while", "later"),
        tool("wait", {"minutes": "two"}, ["a", 1, None]),
        tool("wait", {}, {"clock": 5, "updates": "none yet"}),
        tool("wait", {}, {"clock": "2026-13-40T99:99:00Z", "updates": ["text", {"at": 3}, None]}),
        tool("wait", None, None),
        tool("sleep_until_next_event", {}, "asleep", {"panel": "ward"}),
        tool("sleep_until_next_event", {}, {"events": "none"}, {"panel": {"minute": "noon"}}),
        tool("sleep_until_next_event", [], {"events": [7, "note", {"at_minutes": "x"}]}),
        tool("sleep_until_next_event", {}, None, {"termination": "no_pending_wake"}),
        tool("schedule_wake", "tomorrow", [1, 2]),
        tool("schedule_wake", {"at": None}, {"events": None}, {"panel": {"minute": -5}}),
    ],
)
def test_answers_of_any_shape_are_played(browser_page: Any, tmp_path: Path, frame: Frame) -> None:
    lines = heard(browser_page, tmp_path, PANEL, frame, frame)

    assert len(lines) > 3
