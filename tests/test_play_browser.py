from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_ehr_web_browser import _require_browser

from charcot_gym import load_tasks
from charcot_gym.play import reference_playthrough, render_html

TASKS = {task.id: task for task in load_tasks()}
# Milliseconds a page may take to show its first screen.
OPENS_WITHIN = 10_000


@pytest.fixture
def browser_page() -> Iterator[Any]:
    _require_browser()
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 760, "height": 540})
        page.errors = []
        page.on("pageerror", lambda error: page.errors.append(str(error)))
        yield page
        browser.close()


def open_page(page: Any, tmp_path: Path, *task_ids: str) -> list[dict[str, Any]]:
    html = render_html([reference_playthrough(TASKS[task_id]) for task_id in task_ids])
    (tmp_path / "play.html").write_text(html, encoding="utf-8")
    page.goto((tmp_path / "play.html").as_uri())
    page.wait_for_function("document.getElementById('hint').textContent", timeout=OPENS_WITHIN)
    payload = html.split('type="application/json">')[1].split("</script>", maxsplit=1)[0]
    cases: list[dict[str, Any]] = json.loads(payload)["cases"]
    return cases


def told(page: Any) -> str:
    text: str = page.locator("#told").text_content()
    return text


def test_a_case_plays_to_the_result_with_the_keyboard(browser_page: Any, tmp_path: Path) -> None:
    open_page(browser_page, tmp_path, "smoke-precision")
    browser_page.wait_for_function(
        "document.getElementById('told').textContent", timeout=OPENS_WITHIN
    )
    assert told(browser_page) == "Smoke: smoke-precision"

    browser_page.keyboard.press("p")
    heard = set()
    for _ in range(40):
        browser_page.keyboard.press("z")
        heard.add(told(browser_page))

    assert any("LEADER: Let me inspect your work." in line for line in heard)
    assert browser_page.errors == []


def test_a_case_with_a_large_attachment_opens_at_once(browser_page: Any, tmp_path: Path) -> None:
    started = time.monotonic()
    open_page(browser_page, tmp_path, "ips-summary-hard-public-011")
    browser_page.wait_for_function(
        "document.getElementById('told').textContent", timeout=OPENS_WITHIN
    )

    # Laying out the encoded attachment letter by letter used to take several times this.
    assert time.monotonic() - started < OPENS_WITHIN / 2000
    assert browser_page.errors == []


def test_a_click_picks_the_trainer_under_the_pointer(browser_page: Any, tmp_path: Path) -> None:
    open_page(browser_page, tmp_path, "claims-public-001", "claims-hard-public-001")
    screen = browser_page.locator("#screen").bounding_box()
    scale = screen["width"] / 240
    # Walk to the building both cases share and knock, which lists them.
    browser_page.keyboard.press("z")
    browser_page.wait_for_function("!town.path && doorAt()", timeout=OPENS_WITHIN)
    browser_page.keyboard.press("z")
    browser_page.wait_for_function("town.pick && rows.length", timeout=OPENS_WITHIN)
    second = browser_page.evaluate("town.pick.lot.runs[1].task.id")

    # The second of two rows starts 134 game pixels from the top.
    browser_page.mouse.click(screen["x"] + 100 * scale, screen["y"] + 140 * scale)
    browser_page.wait_for_function("current", timeout=OPENS_WITHIN)

    assert browser_page.evaluate("current.task.id") == second


def test_details_show_the_move_as_recorded(browser_page: Any, tmp_path: Path) -> None:
    cases = open_page(browser_page, tmp_path, "clinical-reasoning-hard-public-001")

    # The open menu holds the case still; before it, the trainer may have walked on by itself.
    browser_page.keyboard.press("Enter")
    shown = browser_page.evaluate("current.beats[current.beat].frame")
    for key in ("ArrowDown", "ArrowDown", "z"):
        browser_page.keyboard.press(key)

    # The page shows the details on its next drawn frame, not on the key press.
    details = browser_page.locator("#details")
    details.wait_for(state="visible", timeout=OPENS_WITHIN)
    assert json.loads(details.text_content()) == cases[0]["runs"][0]["frames"][shown]


def test_a_long_list_of_cases_scrolls_under_the_pointer(browser_page: Any, tmp_path: Path) -> None:
    open_page(browser_page, tmp_path, *(f"claims-hard-mm-public-00{n}" for n in range(1, 7)))
    screen = browser_page.locator("#screen").bounding_box()
    scale = screen["width"] / 240
    browser_page.keyboard.press("z")
    browser_page.wait_for_function("!town.path && doorAt()", timeout=OPENS_WITHIN)
    browser_page.keyboard.press("z")
    browser_page.wait_for_function("town.pick && rows.length", timeout=OPENS_WITHIN)
    last = browser_page.evaluate("town.pick.lot.runs[5].task.id")

    # The arrow sits at the right edge of the fourth and last row shown.
    for _ in range(2):
        browser_page.mouse.click(screen["x"] + 224 * scale, screen["y"] + 142 * scale)
        browser_page.wait_for_timeout(100)
    assert browser_page.evaluate("current") is None
    browser_page.mouse.click(screen["x"] + 100 * scale, screen["y"] + 142 * scale)
    browser_page.wait_for_function("current", timeout=OPENS_WITHIN)

    assert browser_page.evaluate("current.task.id") == last
    assert browser_page.errors == []
