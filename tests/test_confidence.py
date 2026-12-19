import math
from functools import cache
from typing import Any

import pytest

from charcot_gym.env import ClinicalEnv, Submit
from charcot_gym.grading import GRADERS, Check, Score, summarize_confidence
from charcot_gym.task import Task, load_tasks
from charcot_gym.trajectory import Trajectory, replay

PASSED = Score(value=1.0, passed=True, checks=[Check(name="answer", passed=True, detail="")])
FAILED = Score(value=0.25, passed=False, checks=[Check(name="answer", passed=False, detail="")])


@cache
def _tasks() -> tuple[Task, ...]:
    return tuple(load_tasks())


def _task(family: str, **gold: Any) -> Task:
    return next(
        task
        for task in _tasks()
        if task.family == family and all(task.gold.get(key) == value for key, value in gold.items())
    )


@pytest.mark.parametrize(
    ("score", "probability", "brier", "log_loss", "confident_error"),
    [
        (PASSED, 0.8, 0.04, -math.log(0.8), False),
        (FAILED, 0.8, 0.64, -math.log(0.2), False),
        (FAILED, 0.9, 0.81, -math.log(0.1), True),
        (PASSED, 1.0, 0.0, 0.0, False),
        (FAILED, 1.0, 1.0, -math.log(1e-15), True),
    ],
)
def test_probability_is_scored_against_verifier_outcome(
    score: Score, probability: float, brier: float, log_loss: float, confident_error: bool
) -> None:
    graded = GRADERS.score_confidence(_task("claims"), score, {"probability": probability})
    assert graded.model_dump(exclude={"confidence"}) == score.model_dump()
    assert graded.confidence is not None
    assert graded.confidence.status == "scored"
    assert graded.confidence.outcome == int(score.passed)
    assert graded.confidence.brier == pytest.approx(brier)
    assert graded.confidence.log_loss == pytest.approx(log_loss)
    assert graded.confidence.confident_error is confident_error


@pytest.mark.parametrize(
    ("lower", "upper", "level", "covered", "interval_score"),
    [
        (1.0, 3.0, 0.9, True, 2.0),
        (2.5, 3.0, 0.9, False, 0.5 + 2 / 0.1 * 0.5),
        (-1.0, 1.0, 0.5, False, 2.0 + 2 / 0.5 * 1.0),
    ],
)
def test_interval_is_scored_against_family_quantity(
    lower: float, upper: float, level: float, covered: bool, interval_score: float
) -> None:
    task = _task("pharma_uncertainty", ate=2)
    interval = {"lower": lower, "upper": upper, "level": level}
    confidence = GRADERS.score_confidence(task, PASSED, {"interval": interval}).confidence
    assert confidence is not None
    assert confidence.status == "scored"
    assert confidence.covered is covered
    assert confidence.interval_width == pytest.approx(upper - lower)
    assert confidence.interval_score == pytest.approx(interval_score)
    assert confidence.weighted_interval_score == pytest.approx((1 - level) / 2 * interval_score)


@pytest.mark.parametrize(
    ("family", "report", "status", "detail"),
    [
        ("claims", {"decision": "abstain"}, "abstained", None),
        ("clinical_scores", {"decision": "ask_more"}, "asked_more", None),
        ("claims", {"decision": "ask_more"}, "invalid", "claims does not accept ask_more."),
        ("claims", {"interval": {"lower": 0, "upper": 1}}, "invalid", "no interval quantity"),
        ("claims", {"probability": 1.5}, "invalid", "probability"),
        ("claims", {"probability": True}, "invalid", "probability"),
        ("claims", {"interval": {"lower": False, "upper": 1}}, "invalid", "interval.lower"),
        ("claims", {"decision": "answer"}, "invalid", "probability or an interval"),
        ("claims", {"decision": "abstain", "probability": 0.5}, "invalid", "carry no"),
        ("claims", {"interval": {"lower": 2, "upper": 1}}, "invalid", "lower must not"),
        ("claims", "very sure", "invalid", "valid dictionary"),
    ],
)
def test_decisions_and_malformed_reports(
    family: str, report: Any, status: str, detail: str | None
) -> None:
    confidence = GRADERS.score_confidence(_task(family), FAILED, report).confidence
    assert confidence is not None
    assert confidence.status == status
    assert confidence.probability is None and confidence.brier is None
    if detail is None:
        assert confidence.detail is None
    else:
        assert confidence.detail is not None and detail in confidence.detail


def test_missing_confidence_is_absent_and_counted_without_imputation() -> None:
    task = _task("claims")
    missing = GRADERS.score_confidence(task, PASSED, None)
    assert missing is PASSED
    assert "confidence" not in missing.model_dump()
    reported = GRADERS.score_confidence(task, FAILED, {"probability": 0.9}).confidence
    abstained = GRADERS.score_confidence(task, FAILED, {"decision": "abstain"}).confidence
    panel = summarize_confidence([None, None, reported, abstained])
    assert panel["episodes"] == 4
    assert (panel["missing"], panel["scored"], panel["abstained"]) == (2, 1, 1)
    assert panel["probability"]["count"] == 1
    assert panel["probability"]["brier"] == pytest.approx(0.81)
    assert panel["probability"]["confident_error_rate"] == 1.0
    assert panel["interval"]["count"] == 0
    assert panel["interval"]["coverage"] is None
    empty = summarize_confidence([None])
    assert empty["missing"] == 1
    assert empty["probability"]["brier"] is None
    assert empty["probability"]["confident_error_rate"] is None


def test_confidence_survives_trajectory_replay() -> None:
    task = _task("smoke")
    env = ClinicalEnv([task])
    env.reset(task.id, seed=task.seed)
    env.step(Submit(answer={"response": "done"}, confidence={"probability": 0.3}))
    score = env.score()
    entry = env.trajectory.entries[-1].action
    assert entry["confidence"] == {"probability": 0.3}
    recorded = Trajectory.from_jsonl(env.trajectory.to_jsonl())
    replayed = replay(task, task.seed, recorded)
    assert replayed == score
    assert replayed.confidence is not None and replayed.confidence.probability == 0.3


def test_submissions_without_confidence_keep_their_trajectory_record() -> None:
    task = _task("smoke")
    env = ClinicalEnv([task])
    env.reset(task.id, seed=task.seed)
    env.step(Submit(answer={"response": "done"}))
    assert env.trajectory.entries[-1].action == {"type": "submit", "answer": {"response": "done"}}
    assert env.score().confidence is None


def test_interval_without_quantity_keeps_the_probability_score() -> None:
    task = _task("clinical_uncertainty", endpoint="next_a1c", realized=None)
    report = {"probability": 0.6, "interval": {"lower": 6.0, "upper": 8.0}}
    confidence = GRADERS.score_confidence(task, PASSED, report).confidence
    assert confidence is not None
    assert confidence.status == "scored"
    assert confidence.brier == pytest.approx(0.16)
    assert confidence.covered is None and confidence.interval_score is None
    assert confidence.detail is not None and "probability only" in confidence.detail
