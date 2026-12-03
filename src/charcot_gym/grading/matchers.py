"""Python matchers that decide assertions over selected values."""

from __future__ import annotations

import operator
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, NamedTuple, Protocol

from charcot_gym.grading.state import GradingState


class Verdict(NamedTuple):
    passed: bool
    detail: str = ""


class Matcher(Protocol):
    def __call__(self, values: Sequence[Any], state: GradingState) -> Verdict: ...


_OPERATORS: dict[str, Callable[[Any, Any], bool]] = {
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
}


def _decimal(value: Any) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


@dataclass(frozen=True)
class Count:
    """Pass when the number of selected values satisfies `op` against `expected`."""

    op: str
    expected: int

    def __post_init__(self) -> None:
        if self.op not in _OPERATORS:
            raise ValueError(f"unknown comparison: {self.op}")

    def __call__(self, values: Sequence[Any], state: GradingState) -> Verdict:
        passed = _OPERATORS[self.op](len(values), self.expected)
        return Verdict(passed, f"{len(values)} value(s) selected")


def exists() -> Count:
    return Count("ge", 1)


def empty() -> Count:
    return Count("eq", 0)


@dataclass(frozen=True)
class Compare:
    """Compare every selected value with `expected`; an empty selection fails."""

    op: str
    expected: Any
    quantifier: str = "all"

    def __post_init__(self) -> None:
        if self.op not in _OPERATORS or self.quantifier not in {"all", "any"}:
            raise ValueError("unsupported comparison")

    def __call__(self, values: Sequence[Any], state: GradingState) -> Verdict:
        if not values:
            return Verdict(False, "no value selected")
        compare = _OPERATORS[self.op]
        expected = _decimal(self.expected) if self.op not in {"eq", "ne"} else self.expected
        results = [
            compare(_decimal(value), expected)
            if self.op not in {"eq", "ne"}
            else _same(value, self.expected) == (self.op == "eq")
            for value in values
            if self.op in {"eq", "ne"} or _decimal(value) is not None
        ]
        if len(results) != len(values):
            return Verdict(False, "a selected value is not numeric")
        passed = all(results) if self.quantifier == "all" else any(results)
        return Verdict(passed, f"{self.quantifier} {self.op} {self.expected!r}")


@dataclass(frozen=True)
class QuantityClose:
    """Match a Quantity by value within `tolerance` and by UCUM `system` and `code`."""

    value: Any
    code: str
    system: str = "http://unitsofmeasure.org"
    tolerance: Any = 0

    def __call__(self, values: Sequence[Any], state: GradingState) -> Verdict:
        expected = _decimal(self.value)
        tolerance = _decimal(self.tolerance) or Decimal(0)
        for item in values:
            if not isinstance(item, Mapping):
                continue
            actual = _decimal(item.get("value"))
            if (
                actual is not None
                and expected is not None
                and abs(actual - expected) <= tolerance
                and item.get("code") == self.code
                and item.get("system") == self.system
            ):
                return Verdict(True, "quantity matches")
        return Verdict(False, f"no quantity {self.value} {self.code}")


@dataclass(frozen=True)
class SameSet:
    """Compare selected values with `expected`, as a set or in order."""

    expected: tuple[Hashable, ...]
    ordered: bool = False

    def __call__(self, values: Sequence[Any], state: GradingState) -> Verdict:
        if self.ordered:
            passed = tuple(values) == self.expected
        else:
            passed = _counts(values).keys() == _counts(self.expected).keys()
        return Verdict(passed, "values match" if passed else "values differ")


def _counts(values: Iterable[Any]) -> dict[Any, int]:
    counts: dict[Any, int] = {}
    for value in values:
        key = repr(value) if not isinstance(value, Hashable) else value
        counts[key] = counts.get(key, 0) + 1
    return counts


@dataclass(frozen=True)
class ValueSet:
    """A closed, versioned set of `(system, code)` pairs."""

    url: str
    version: str
    codes: frozenset[tuple[str, str]]

    def contains(self, coding: Any) -> bool:
        return isinstance(coding, Mapping) and (coding.get("system"), coding.get("code")) in (
            self.codes
        )


@dataclass(frozen=True)
class InValueSet:
    """Pass when selected codings belong to `valueset`; a code from another system never does."""

    valueset: ValueSet
    quantifier: str = "any"

    def __call__(self, values: Sequence[Any], state: GradingState) -> Verdict:
        codings = [coding for value in values for coding in _codings(value)]
        found = [self.valueset.contains(coding) for coding in codings]
        passed = bool(found) and (all(found) if self.quantifier == "all" else any(found))
        return Verdict(passed, f"{sum(found)} of {len(found)} coding(s) in {self.valueset.url}")


@dataclass(frozen=True)
class CodeHierarchy:
    """A local, versioned is-a hierarchy for one code system."""

    system: str
    version: str
    parents: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def subsumes(self, ancestor: str, code: str) -> bool:
        seen: set[str] = set()
        pending = [code]
        while pending:
            current = pending.pop()
            if current == ancestor:
                return True
            if current in seen:
                continue
            seen.add(current)
            pending.extend(self.parents.get(current, ()))
        return False


@dataclass(frozen=True)
class SubsumedBy:
    """Pass when a selected coding is `ancestor` or one of its descendants in `hierarchy`."""

    hierarchy: CodeHierarchy
    ancestor: str

    def __call__(self, values: Sequence[Any], state: GradingState) -> Verdict:
        for value in values:
            for coding in _codings(value):
                code = coding.get("code")
                if (
                    coding.get("system") == self.hierarchy.system
                    and isinstance(code, str)
                    and self.hierarchy.subsumes(self.ancestor, code)
                ):
                    return Verdict(True, f"{code} is subsumed by {self.ancestor}")
        return Verdict(False, f"no coding subsumed by {self.ancestor}")


@dataclass(frozen=True)
class Predicate:
    """A family matcher implemented as a function of the selected values and state."""

    test: Callable[[Sequence[Any], GradingState], bool | Verdict]
    detail: str = ""
    failure: str | None = None

    def __call__(self, values: Sequence[Any], state: GradingState) -> Verdict:
        result = self.test(values, state)
        if isinstance(result, Verdict):
            return result
        return Verdict(bool(result), self.detail if result else self.failure or self.detail)


def _codings(value: Any) -> list[Mapping[str, Any]]:
    if not isinstance(value, Mapping):
        return []
    coding = value.get("coding")
    if isinstance(coding, list):
        return [item for item in coding if isinstance(item, Mapping)]
    return [value] if "code" in value else []


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return bool(left == right)
