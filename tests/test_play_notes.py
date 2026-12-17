from __future__ import annotations

import os
from typing import Any

import pytest

from charcot_gym import load_tasks
from charcot_gym.play import reference_playthrough, render_html
from charcot_gym.play.frames import Frame, Playthrough
from charcot_gym.play.viewer import scenes

TASKS = {task.id: task for task in load_tasks()}
SHEETS = {"notebook", "memo", "slip", "declined"}

# Every beat is drawn once, so a screen that cannot draw what was recorded fails here.
BEATS = """() => RUNS.map(run => {
  current = run; menu = null;
  return run.beats.map((beat, n) => {
    go(n); current.started = now - 1e6; draw();
    const tool = run.frames[beat.frame].action?.name || "";
    return { tool, kind: beat.kind, over: beat.over || "", lines: beat.lines || [] };
  });
})"""


def beats(played: Playthrough) -> list[dict[str, Any]]:
    browsers = pytest.importorskip("playwright.sync_api")
    try:
        with browsers.sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.set_content(render_html([played]))
            page.wait_for_function("typeof RUNS !== 'undefined' && RUNS.length > 0")
            shown: list[dict[str, Any]] = page.evaluate(BEATS)[0]
            browser.close()
    except Exception as error:
        if os.environ.get("CHARCOT_REQUIRE_BROWSER") == "1":
            raise
        pytest.skip(f"Playwright Chromium is unavailable: {error}")
    assert errors == []
    return shown


def tool_frame(name: str, arguments: Any, result: Any) -> Frame:
    action = {"type": "tool", "name": name, "arguments": arguments}
    return Frame(action=action, result=result, info={}, done=False)


def synthetic(task_id: str, *frames: Frame) -> Playthrough:
    played = reference_playthrough(TASKS[task_id])
    return played.model_copy(update={"frames": (played.frames[0], *frames, played.frames[-1])})


def told(shown: list[dict[str, Any]], tool: str) -> str:
    return " ".join(line for beat in shown if beat["tool"] == tool for line in beat["lines"])


def test_clinic_has_a_notebook_and_a_colleague_at_the_desk() -> None:
    room = scenes()["clinical_reasoning"]

    assert room["art"].startswith("notes_")
    assert {"notes", "desk"} <= set(room["spots"])


def test_assessments_are_written_as_notebook_pages() -> None:
    shown = beats(reference_playthrough(TASKS["clinical-reasoning-hard-public-001"]))

    pages = [beat for beat in shown if beat["tool"] == "record_assessment"]
    assert {beat["kind"] for beat in pages} == {"walk", "use", "say", "notebook"}
    written = told(shown, "record_assessment")
    assert "opens the notebook" in written and "turns to a new page" in written
    assert "refuted" in written and "confirmed" in written
    assert "{" not in written and "impression" not in written


def test_a_summary_already_written_is_not_copied_again() -> None:
    shown = beats(reference_playthrough(TASKS["acute_care-hard-public-001"]))

    sheets = [beat["lines"][0] for beat in shown if beat["kind"] == "notebook"]
    assert sum(line.startswith("ST elevation") for line in sheets) == 1
    assert sum(line.startswith("1. I21.02") for line in sheets) == 1


def test_a_colleague_fills_in_the_slip_handed_over() -> None:
    shown = beats(reference_playthrough(TASKS["clinical-scores-hard-public-002"]))

    asked = [beat for beat in shown if beat["tool"] == "ask_clinician"]
    slips = [beat for beat in asked if beat["kind"] == "slip"]
    assert len(slips) == 2
    assert ":" not in slips[0]["lines"][0] and slips[1]["lines"][0].startswith(slips[0]["lines"][0])
    assert {beat["over"] for beat in asked if beat["kind"] == "say"} == {"colleague"}
    assert "{" not in told(shown, "ask_clinician")


def test_messages_are_answered_on_the_intercom() -> None:
    shown = beats(reference_playthrough(TASKS["care_panel-public-001"]))

    replies = [beat for beat in shown if beat["tool"] == "reply"]
    assert {beat["over"] for beat in replies if beat["kind"] == "say"} == {"intercom"}
    assert any(beat["kind"] == "declined" for beat in replies)
    spoken = told(shown, "reply")
    assert "The reply was delivered." in spoken and "The request was declined." in spoken
    assert "event_id" not in spoken and "{" not in spoken


def test_memos_are_kept_and_read_again() -> None:
    shown = beats(
        synthetic(
            "care_panel-public-001",
            tool_frame("memory_read", {}, {"memory": {}}),
            tool_frame(
                "memory_write",
                {"key": "follow-up", "text": "Call the synthetic patient after the next result."},
                {"key": "follow-up", "written": True},
            ),
            tool_frame("memory_read", {}, {"memory": {"follow-up": "Call the synthetic patient."}}),
            tool_frame(
                "memory_read",
                {"key": "follow-up"},
                {"key": "follow-up", "text": "Call the synthetic patient after the next result."},
            ),
            tool_frame("memory_read", {"key": "absent"}, {"key": "absent", "text": None}),
        )
    )

    assert [beat["tool"] for beat in shown if beat["kind"] == "memo"] == [
        "memory_write",
        "memory_read",
        "memory_read",
    ]
    assert "No memo has been kept yet." in told(shown, "memory_read")
    assert "No memo is kept under that name." in told(shown, "memory_read")
    assert "{" not in told(shown, "memory_read") + told(shown, "memory_write")


ODD: list[Any] = [None, "text", 7, True, [], [None, "text", 3], {}, {"nested": {"deep": [1, {}]}}]


@pytest.mark.parametrize("family_task", ["clinical-reasoning-public-001", "care_panel-public-001"])
def test_unexpected_shapes_are_still_played(family_task: str) -> None:
    tools = ("record_assessment", "memory_read", "memory_write", "ask_clinician", "reply")
    frames = [tool_frame(tool, {}, odd) for tool in tools for odd in ODD]
    for odd in ODD:
        frames += [
            tool_frame(
                "record_assessment",
                {
                    "summary": odd,
                    "findings": odd,
                    "differential": odd,
                    "plan": odd,
                    "next_step": odd,
                },
                {"updates": odd, "phase": odd, "clock": odd},
            ),
            tool_frame("record_assessment", {"differential": [odd, {"rank": odd}]}, odd),
            tool_frame("memory_write", {"key": odd, "text": odd}, {"written": odd}),
            tool_frame("memory_read", {"key": odd}, {"memory": odd, "text": odd}),
            tool_frame("memory_read", {"key": odd}, {"key": odd, "text": odd}),
            tool_frame("ask_clinician", {"question": odd, "fields": odd}, {"answers": odd}),
            tool_frame("ask_clinician", {"fields": ["a"]}, {"answers": {"a": odd}}),
            tool_frame("reply", {"event_id": odd, "text": odd, "refusal_reason": odd}, odd),
            tool_frame(
                "reply", {"event_id": "e"}, {"resourceType": "OperationOutcome", "issue": odd}
            ),
        ]

    shown = beats(synthetic(family_task, *frames))

    assert len({beat["tool"] for beat in shown} & set(tools)) == len(tools)
    assert all(isinstance(line, str) for beat in shown for line in beat["lines"])
