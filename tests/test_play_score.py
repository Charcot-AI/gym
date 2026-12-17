from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from test_ehr_web_browser import _require_browser
from test_live import follow, oracle_model, public_task

from charcot_gym import load_tasks
from charcot_gym.env import INVALID_ACTION_LIMIT
from charcot_gym.grading import GRADERS, Check, Score
from charcot_gym.grading.families.clinical_reasoning import GATES
from charcot_gym.play import (
    Badge,
    Stamp,
    TrainerCard,
    load_record,
    reference_playthrough,
    render_html,
)

TASKS = {task.id: task for task in load_tasks()}
CLINICAL = "clinical-reasoning-hard-public-001"
CLAIMS = "claims-hard-mm-public-001"
PANEL = next(task.id for task in TASKS.values() if task.family == "care_panel")
UNGATED = next(
    task.id for task in TASKS.values() if task.family == "claims" and not GRADERS.gates(task)
)
DETAIL = (
    "Needed facts 3/8; excess test cost $0 over $65 needed; 0 unnecessary acquisitions; "
    "the reassessment was recorded before the result of the last test had arrived."
)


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


def payload(html: str) -> dict[str, Any]:
    found = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
    assert found
    return json.loads(found.group(1))


def scored(task_id: str, score: Score | None = None, **spent: Any) -> Any:
    played = reference_playthrough(TASKS[task_id])
    return played.model_copy(update={**({"score": score} if score else {}), **spent})


def opened(page: Any, tmp_path: Path, html: str) -> None:
    (tmp_path / "play.html").write_text(html, encoding="utf-8")
    page.goto((tmp_path / "play.html").as_uri())
    # Several trainers start on the town map, so the page is ready before any line is told.
    page.wait_for_function("RUNS.length", timeout=10_000)
    page.keyboard.press("p")


def told_after_result(page: Any) -> list[str]:
    """Jump to the result and return every line told after it."""
    page.evaluate("go(current.beats.findIndex(beat => beat.kind === 'result'))")
    page.wait_for_timeout(100)
    lines: list[str] = []
    while page.evaluate("current.beat < current.beats.length - 1"):
        page.keyboard.press("z")
        lines.append(page.locator("#told").text_content().strip())
    return list(dict.fromkeys(lines))


def run_summary(root: Path, families: dict[str, dict[str, Any]], attempts: int = 2) -> Path:
    block = {"mean_score": 0.5, "pass_rate": 0.5, "task_count": 2, "ci_95": [0.4, 0.6]}
    block |= {"pass_at_k": {"2": 1.0}, "pass_power_k": {"2": 0.5}, "total_cost_usd": 1.25}
    summary = {"split": "public", "model": "synthetic/model", "attempts": attempts}
    summary |= {"overall": block, "families": families}
    (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return root


def test_page_carries_the_limits_and_what_the_attempt_spent() -> None:
    played = scored(CLINICAL, cost_usd=0.5, usage={"prompt_tokens": 9, "completion_tokens": 3})

    data = payload(render_html([played]))

    case = data["cases"][0]
    assert case["task"]["invalid_action_limit"] == INVALID_ACTION_LIMIT
    assert case["task"]["gates"] == [
        {"name": name, "effect": "factor" if name == "no_premature_closure" else "zero"}
        for name in GATES
    ]
    assert case["runs"][0]["cost_usd"] == 0.5
    assert case["runs"][0]["usage"] == {"prompt_tokens": 9, "completion_tokens": 3}
    assert "wall_time_s" not in case["runs"][0]
    assert "cost_usd" not in payload(render_html([scored(CLINICAL)]))["cases"][0]["runs"][0]


def test_live_match_reports_the_limit_and_what_it_spent(tmp_path: Path) -> None:
    task = public_task("claims")

    events = follow(task, oracle_model(task), tmp_path)

    assert events[0]["task"]["invalid_action_limit"] == INVALID_ACTION_LIMIT
    assert events[0]["task"]["gates"] == [
        {"name": name, "effect": effect} for name, effect in GRADERS.gates(task).items()
    ]
    ended = next(event for event in events if event["type"] == "ended")
    record = json.loads((tmp_path / "episodes.jsonl").read_text().splitlines()[0])
    assert ended["cost_usd"] == record["cost_usd"]
    assert ended["usage"] == record["usage"]
    assert ended["wall_time_s"] == record["wall_time_s"]


def test_record_sums_up_a_public_run(tmp_path: Path) -> None:
    families = {"acute_care": {"pass_rate": 1.0, "task_count": 5, "mean_score": 1.0}}

    record = load_record(run_summary(tmp_path, families))

    assert record["trainer"] == "synthetic/model"
    assert record["families"]["acute_care"]["pass_rate"] == 1.0
    assert record["overall"]["total_cost_usd"] == 1.25


def test_private_run_has_no_trainer_record(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(json.dumps({"split": "private"}), encoding="utf-8")

    with pytest.raises(ValueError, match="public"):
        load_record(tmp_path)


def test_many_passed_checks_read_like_a_number(browser_page: Any, tmp_path: Path) -> None:
    opened(browser_page, tmp_path, render_html([scored(CLAIMS)]))

    counted = {n: browser_page.evaluate(f"SCORE.balls({n})") for n in range(250)}

    assert counted[58] == [["ultra"] * 5, ["great", "poke", "poke", "poke"]]
    assert counted[0] == [[], []]
    assert counted[123] == [["master", "ultra", "ultra"], ["poke"] * 3]
    worth = {"master": 100, "ultra": 10, "great": 5, "poke": 1}
    for n, (tens, units) in counted.items():
        assert sum(worth[name] for name in tens + units) == n
        assert tens.count("ultra") <= 9 and units.count("great") <= 1 and units.count("poke") <= 4
    assert browser_page.errors == []


def test_leader_tells_each_failed_check_in_full(browser_page: Any, tmp_path: Path) -> None:
    checks = [Check(name=f"fact_{n}", passed=True, detail="") for n in range(40)]
    checks += [
        Check(name="acquisition", passed=False, detail=DETAIL),
        Check(name="phase_order", passed=False, detail="Exam came before history."),
    ]
    score = Score(value=0.2, passed=False, checks=checks)
    opened(browser_page, tmp_path, render_html([scored(CLAIMS, score, cost_usd=0.5)]))

    told = " ".join(told_after_result(browser_page))

    # The game font draws "$" as another currency, so dollar amounts are spelled out.
    for words in DETAIL.replace("$0", "0 USD").replace("$65", "65 USD").split():
        assert words in told
    assert "Phase order" in told and "Exam came before history." in told
    assert "Fact" not in told
    assert "Model cost: 0.50 USD" in told
    assert browser_page.errors == []


def test_result_lists_every_component_the_grader_reported(
    browser_page: Any, tmp_path: Path
) -> None:
    components = {f"part_{n}": n / 10 for n in range(10)}
    score = Score(value=0.5, passed=False, checks=[], components=components)
    opened(browser_page, tmp_path, render_html([scored(CLAIMS, score)]))

    told = " ".join(told_after_result(browser_page))

    # The trail holds six rooms; the rest follow on its next page.
    for name in list(components)[6:]:
        assert name.capitalize().replace("_", " ") in told
    assert "Model cost" not in told
    assert browser_page.errors == []


def test_result_counts_the_gates_held_under_each_effect(browser_page: Any, tmp_path: Path) -> None:
    played = scored(CLINICAL)
    checks = [
        check.model_copy(update={"passed": check.name != "grounded"})
        for check in played.score.checks
    ]
    score = played.score.model_copy(update={"value": 0.0, "passed": False, "checks": checks})
    html = render_html([scored(CLINICAL, score), scored(CLAIMS), scored(PANEL), scored(UNGATED)])
    opened(browser_page, tmp_path, html)

    clinical, claims, panel, ungated = (
        browser_page.evaluate(f"SCORE.gates(RUNS[{n}])") for n in range(4)
    )

    assert clinical == [
        {"effect": "zero", "item": "master", "held": 4, "total": 5, "failed": ["grounded"]},
        {"effect": "factor", "item": "ultra", "held": 1, "total": 1, "failed": []},
    ]
    # A claim counts the gates of its own task, however many they are.
    total = len(GRADERS.gates(TASKS[CLAIMS]))
    assert total > 23
    assert claims == [
        {"effect": "zero", "item": "master", "held": total, "total": total, "failed": []}
    ]
    critical = len(GRADERS.gates(TASKS[PANEL]))
    assert panel == [
        {"effect": "fail", "item": "poke", "held": critical, "total": critical, "failed": []}
    ]
    # A grader with no gates shows no ball.
    assert ungated == []
    assert browser_page.errors == []


def test_episode_stopped_by_a_limit_goes_black_before_the_inspection(
    browser_page: Any, tmp_path: Path
) -> None:
    played = scored(CLAIMS, Score(value=0.0, passed=False, checks=[]))
    last = played.frames[-1]
    stopped = last.model_copy(update={"info": {**last.info, "termination": "max_steps"}})
    played = played.model_copy(update={"frames": (*played.frames[:-1], stopped)})
    opened(browser_page, tmp_path, render_html([played, scored(CLAIMS)]))

    kinds = browser_page.evaluate("RUNS[0].beats.map(beat => beat.kind)")
    black = browser_page.evaluate(
        "RUNS[0].beats.find(beat => beat.kind === 'score_blackout').lines"
    )

    assert kinds.index("score_blackout") < kinds.index("inspect")
    assert black[0] == "Max steps"
    browser_page.evaluate("enter(RUNS[0])")
    told = " ".join(told_after_result(browser_page))
    assert "Ended by" not in told
    # A case the trainer handed in has no blackout.
    assert "score_blackout" not in browser_page.evaluate("RUNS[1].beats.map(beat => beat.kind)")
    assert browser_page.errors == []


def test_match_without_a_score_ends_on_the_reported_error(
    browser_page: Any, tmp_path: Path
) -> None:
    opened(browser_page, tmp_path, render_html([scored(CLAIMS)]))

    browser_page.evaluate(
        "RUNS[0].beats.length = 3;"
        " endRun(RUNS[0], { status: 'errored', error: 'provider timeout', score: null })"
    )
    last = browser_page.evaluate("RUNS[0].beats.at(-1)")

    assert last["kind"] == "score_blackout"
    assert "provider timeout" in last["lines"]
    assert browser_page.errors == []


@pytest.mark.parametrize(
    "score",
    [
        Score(value=0, passed=False, checks=[]),
        Score(value=1, passed=True, checks=[Check(name="only", passed=True, detail="")]),
        Score(
            value=0.5,
            passed=False,
            checks=[Check(name=f"c{n}", passed=n % 2 == 0, detail="") for n in range(130)],
            components={f"part_{n}": n / 10 for n in range(10)},
        ),
    ],
    ids=["no checks", "one check", "many checks and components"],
)
def test_any_reported_score_plays_to_the_end(
    browser_page: Any, tmp_path: Path, score: Score
) -> None:
    opened(browser_page, tmp_path, render_html([scored(CLAIMS, score)]))

    browser_page.evaluate("go(current.beats.findIndex(beat => beat.kind === 'inspect'))")
    browser_page.wait_for_timeout(300)
    told_after_result(browser_page)

    assert browser_page.evaluate("current.beat") == browser_page.evaluate(
        "current.beats.length - 1"
    )
    assert browser_page.errors == []


def test_trainer_card_turns_its_pages(browser_page: Any, tmp_path: Path) -> None:
    public = sum(task.family == "claims" for task in TASKS.values())
    families = {"claims": {"pass_rate": 1.0, "task_count": public, "mean_score": 1.0}}
    record = load_record(run_summary(tmp_path, families))
    played = scored(CLAIMS)
    first = played.model_copy(
        update={"player": played.player.model_copy(update={"name": "synthetic/model #1"})}
    )
    second = played.model_copy(
        update={"player": played.player.model_copy(update={"name": "synthetic/model #2"})}
    )
    opened(browser_page, tmp_path, render_html([first, second], records=[record]))
    browser_page.evaluate("enter(RUNS[0])")

    for key in ("Enter", "ArrowDown", "z", *["ArrowDown"] * 12):
        browser_page.keyboard.press(key)
        browser_page.wait_for_timeout(40)

    assert browser_page.evaluate("menu.view") == "TRAINER"
    # The front, the record of the run and the case; the last page is where turning stops.
    assert browser_page.evaluate("menu.pick") >= 2
    browser_page.keyboard.press("x")
    assert browser_page.evaluate("menu.view") == "root"
    assert browser_page.errors == []


def test_stamp_and_tier_progress_follow_what_the_runs_earned(
    browser_page: Any, tmp_path: Path
) -> None:
    played = scored(CLAIMS)
    card = TrainerCard(
        name=played.player.name,
        attempts=3,
        cost_usd=0.0,
        stamps=(Stamp(task_id=CLAIMS, attempts=3, passes=3),),
        badges=(
            Badge(family="claims", difficulty="standard", total=12, cleared=12, golden=12),
            Badge(family="claims", difficulty="hard", total=4, cleared=1, golden=1),
        ),
    )
    opened(browser_page, tmp_path, render_html([played], trainers=[card]))

    assert "GOLD STAMP: passed 3 of 3 tries" in " ".join(told_after_result(browser_page))
    for key in ("Enter", "ArrowDown", "z", "ArrowDown"):
        browser_page.keyboard.press(key)
        browser_page.wait_for_timeout(40)
    assert browser_page.evaluate("menu.view") == "TRAINER"
    assert browser_page.evaluate("menu.pick") == 1
    assert browser_page.errors == []
