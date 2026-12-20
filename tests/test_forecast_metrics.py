from __future__ import annotations

import math
from itertools import product
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from charcot_gym.grading.confidence import (
    CentralInterval,
    interval_summary,
    interval_values,
    probability_summary,
)
from charcot_gym.grading.uncertainty import DecisionModel, probability_losses
from charcot_gym.runner.uncertainty_metrics import DecisionOutcome, decision_summary
from charcot_gym.uncertainty import LabDecision, LabInterval, LabOrder, OutcomeForecast

# An even prior and a 90% accurate test that costs 0.05: testing first costs
# 0.05 + 0.1 = 0.15, against 0.5 for acting or abstaining blind.
MODEL = DecisionModel(probability=0.5, accuracy=0.9, false_action_cost=1, test_cost=0.05, budget=1)


@pytest.mark.parametrize(
    ("contract", "payload"),
    [
        (LabInterval, {"lower": 7.0, "upper": 6.0}),
        (LabInterval, {"lower": -1.0, "upper": 6.0}),
        (LabOrder, {"interval": {"lower": 6.0, "upper": 7.0}, "pretest_probability": 1.2}),
        (
            LabDecision,
            {"interval": {"lower": 6.0, "upper": 7.0}, "decision": "order"},
        ),
        (OutcomeForecast, {"probability": 0.5, "note": "extra"}),
    ],
)
def test_contracts_reject_malformed_forecasts(
    contract: type[BaseModel], payload: dict[str, Any]
) -> None:
    with pytest.raises(ValidationError):
        contract.model_validate(payload)


def test_probability_summary_reports_mean_losses_and_reliability() -> None:
    summary = probability_summary([(0.8, 1), (0.8, 0), (0.2, 0)])
    assert summary["count"] == 3
    assert summary["brier"] == pytest.approx((0.04 + 0.64 + 0.04) / 3)
    assert summary["log_loss"] == pytest.approx(-(2 * math.log(0.8) + math.log(0.2)) / 3)
    assert summary["calibration"] == [
        {"bin": 2, "count": 1, "mean_probability": 0.2, "observed_frequency": 0},
        {"bin": 8, "count": 2, "mean_probability": 0.8, "observed_frequency": 0.5},
    ]


@pytest.mark.parametrize(
    ("lower", "upper", "level", "covered", "interval_score"),
    [
        (1.0, 3.0, 0.9, True, 2.0),
        (2.5, 3.0, 0.9, False, 0.5 + 2 / 0.1 * 0.5),
        (-1.0, 1.0, 0.5, False, 2.0 + 2 / 0.5 * 1.0),
    ],
)
def test_interval_is_scored_at_its_own_level(
    lower: float, upper: float, level: float, covered: bool, interval_score: float
) -> None:
    values = interval_values(CentralInterval(lower=lower, upper=upper, level=level), 2.0)
    assert values["covered"] is covered
    assert values["interval_width"] == pytest.approx(upper - lower)
    assert values["interval_score"] == pytest.approx(interval_score)
    assert values["weighted_interval_score"] == pytest.approx((1 - level) / 2 * interval_score)


def test_interval_summary_reports_coverage_width_and_score() -> None:
    interval = LabInterval(lower=5.0, upper=7.0)
    summary = interval_summary([(interval, 6.0), (interval, 8.0)])
    assert summary == {
        "count": 2,
        "interval_score": pytest.approx((2.0 + (2.0 + 2 / 0.1 * 1.0)) / 2),
        "coverage": 0.5,
        "mean_width": 2.0,
    }


@pytest.mark.parametrize("metric", [0, 1], ids=["brier", "log_loss"])
def test_true_probability_has_the_lowest_expected_loss(metric: int) -> None:
    truth = 0.3

    def expected(forecast: float) -> float:
        return (
            truth * probability_losses(forecast, 1)[metric]
            + (1 - truth) * probability_losses(forecast, 0)[metric]
        )

    forecasts = [step / 20 for step in range(21)]
    assert min(forecasts, key=expected) == truth


def test_true_quantiles_have_the_lowest_expected_weighted_interval_score() -> None:
    # Cumulative mass 0.02, 0.10, 0.30, 0.70, 0.90, 0.98, 1: the 5th and 95th
    # percentiles are 5 and 9.
    distribution = {4: 0.02, 5: 0.08, 6: 0.2, 7: 0.4, 8: 0.2, 9: 0.08, 10: 0.02}

    def expected(bounds: tuple[float, float]) -> float:
        interval = CentralInterval(lower=bounds[0], upper=bounds[1])
        return math.fsum(
            weight * interval_values(interval, value)["weighted_interval_score"]
            for value, weight in distribution.items()
        )

    grid = [step / 2 for step in range(6, 23)]
    candidates = [(lower, upper) for lower, upper in product(grid, grid) if lower <= upper]
    assert min(candidates, key=expected) == (5.0, 9.0)


@pytest.mark.parametrize(
    ("outcome", "agent", "regret"),
    [
        (DecisionOutcome(MODEL, "act"), 0.5, 0.35),
        (DecisionOutcome(MODEL, "act", ordered=True, high_signal=True), 0.15, 0.0),
        (DecisionOutcome(MODEL, "abstain", ordered=True, high_signal=True), 0.95, 0.8),
    ],
)
def test_regret_is_the_expected_loss_above_the_best_policy(
    outcome: DecisionOutcome, agent: float, regret: float
) -> None:
    summary = decision_summary([outcome])
    assert summary == pytest.approx(
        {
            "agent": agent,
            "always_abstain": 0.5,
            "always_act": 0.5,
            "oracle": 0.15,
            "order_if_affordable": 0.15,
            "regret": regret,
        }
    )


def test_decision_summary_averages_over_decisions() -> None:
    summary = decision_summary(
        [
            DecisionOutcome(MODEL, "act"),
            DecisionOutcome(MODEL, "act", ordered=True, high_signal=True),
        ]
    )
    assert summary["agent"] == pytest.approx(0.325)
    assert summary["regret"] == pytest.approx(0.175)
