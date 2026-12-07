"""Proper losses and expected-cost comparisons for the synthetic simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from charcot_gym.uncertainty import ALPHA, Decision, LabInterval, best_decision, terminal_losses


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
    correct = prediction if actual else 1 - prediction
    return (prediction - actual) ** 2, -math.log(max(correct, 1e-15))


@dataclass(frozen=True)
class DecisionModel:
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


@dataclass(frozen=True)
class LabDistribution:
    values: tuple[float, ...]
    probability: float

    @property
    def weights(self) -> tuple[float, ...]:
        return ((1 - self.probability) / 3,) * 3 + (self.probability / 3,) * 3

    def quantile(self, level: float) -> float:
        cumulative = 0.0
        for value, weight in zip(self.values, self.weights, strict=True):
            cumulative += weight
            if cumulative >= level:
                return value
        return self.values[-1]

    def oracle_interval(self) -> LabInterval:
        return LabInterval(lower=self.quantile(ALPHA / 2), upper=self.quantile(1 - ALPHA / 2))

    def excess_loss(self, interval: LabInterval) -> float:
        oracle = self.oracle_interval()
        return max(
            0.0,
            math.fsum(
                weight * (interval_score(interval, value) - interval_score(oracle, value))
                for value, weight in zip(self.values, self.weights, strict=True)
            ),
        )
