"""Proper losses and expected-cost comparisons for forecasts and decisions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from charcot_gym.uncertainty import ALPHA, Decision, best_decision, terminal_losses


class Interval(Protocol):
    @property
    def lower(self) -> float: ...

    @property
    def upper(self) -> float: ...


def pinball(prediction: float, actual: float, quantile: float) -> float:
    error = actual - prediction
    return max(quantile * error, (quantile - 1) * error)


def interval_score(interval: Interval, actual: float, *, alpha: float = ALPHA) -> float:
    return (2 / alpha) * (
        pinball(interval.lower, actual, alpha / 2) + pinball(interval.upper, actual, 1 - alpha / 2)
    )


def probability_losses(prediction: float, actual: int) -> tuple[float, float]:
    """Brier and log loss of one binary probability."""
    correct = prediction if actual else 1 - prediction
    return (prediction - actual) ** 2, -math.log(max(correct, 1e-15))


@dataclass(frozen=True)
class DecisionModel:
    """Expected costs of acting, abstaining, or paying for a noisy test first."""

    probability: float
    accuracy: float
    false_action_cost: float
    test_cost: float
    budget: float
    missing_rate: float = 0.0

    @property
    def can_order(self) -> bool:
        return self.test_cost <= self.budget

    def signal_probability(self, high: bool) -> float:
        accuracy = self.accuracy if high else 1 - self.accuracy
        return accuracy * self.probability + (1 - accuracy) * (1 - self.probability)

    def posterior(self, high: bool) -> float:
        accuracy = self.accuracy if high else 1 - self.accuracy
        marginal = self.signal_probability(high)
        return accuracy * self.probability / marginal if marginal else self.probability

    def losses(self, high: bool | None = None) -> dict[Decision, float]:
        p = self.probability if high is None else self.posterior(high)
        return terminal_losses(p, self.false_action_cost)

    def order_loss(self) -> float:
        measured = sum(
            self.signal_probability(high) * min(self.losses(high).values())
            for high in (False, True)
        )
        return (
            self.test_cost
            + (1 - self.missing_rate) * measured
            + self.missing_rate * min(self.losses().values())
        )

    def baselines(self) -> dict[str, float]:
        losses = self.losses()
        order = self.order_loss() if self.can_order else min(losses.values())
        return {
            "always_act": losses["act"],
            "always_abstain": losses["abstain"],
            "order_if_affordable": order,
            "oracle": min(*losses.values(), order),
        }

    def order_is_optimal(self) -> bool:
        return self.can_order and self.order_loss() < min(self.losses().values())

    def decision_loss(
        self, decision: Decision, high: bool | None = None, *, ordered: bool = False
    ) -> float:
        if high is None and not ordered:
            return self.losses()[decision]
        losses = self.losses(high)
        return self.order_loss() + (losses[decision] - min(losses.values()))

    def oracle_decision(self, high: bool | None = None) -> Decision:
        return best_decision(self.losses(high))
