"""A bounded FHIRPath subset that selects values from grading state.

Selectors only navigate and filter. They never decide whether an assertion passes, never
resolve references, and never read the network or the clock. Supported syntax:

- roots: a resource type (``Observation``), or a variable (``%created``, ``%answer``)
- navigation: ``a.b.c``; lists flatten and missing fields yield an empty collection
- R5 choice types: ``value.ofType(Quantity)`` selects ``valueQuantity``; a bare ``value``
  selects the single populated ``value[x]``
- functions: ``where(cond)``, ``ofType(Type)``, ``first()``, ``last()``, ``distinct()``,
  ``count()``, ``[n]``
- conditions: ``path = literal``, ``path != literal``, joined by ``and``/``or``; literals are
  strings, numbers, booleans or variables
- unions: ``a | b``
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import Any

Collection = list[Any]
Variables = Mapping[str, Any]
_Step = Callable[[Collection, Variables], Collection]

_TOKEN = re.compile(
    r"\s*(?:(?P<string>'(?:[^'\\]|\\.)*')|(?P<number>-?\d+(?:\.\d+)?)"
    r"|(?P<variable>%[A-Za-z_][A-Za-z0-9_]*)|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>!=|=|\||\.|\(|\)|\[|\]|,))"
)
_FUNCTIONS = frozenset({"where", "ofType", "first", "last", "distinct", "count"})
_KEYWORDS = frozenset({"and", "or", "true", "false"})


class SelectorError(ValueError):
    """Raised when a selector uses syntax outside the supported subset."""


class Selector:
    """A compiled selector; call it with the root collections and variables."""

    __slots__ = ("_evaluate", "path")

    def __init__(self, path: str, evaluate: Callable[[Variables], Collection]) -> None:
        self.path = path
        self._evaluate = evaluate

    def __call__(self, variables: Variables) -> Collection:
        return self._evaluate(variables)

    def __repr__(self) -> str:
        return f"Selector({self.path!r})"


@lru_cache(maxsize=4096)
def compile_selector(path: str) -> Selector:
    """Compile `path` once; unsupported syntax fails here rather than during grading."""
    parser = _Parser(path)
    evaluate = parser.expression()
    parser.expect_end()
    return Selector(path, evaluate)


def select(path: str, variables: Variables) -> Collection:
    return compile_selector(path)(variables)


class _Parser:
    def __init__(self, path: str) -> None:
        self.path = path
        self.tokens = _tokenize(path)
        self.position = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take(self, value: str | None = None) -> tuple[str, str]:
        token = self.peek()
        if token is None or (value is not None and token[1] != value):
            raise SelectorError(f"expected {value or 'a token'} in {self.path!r}")
        self.position += 1
        return token

    def expect_end(self) -> None:
        if self.peek() is not None:
            raise SelectorError(f"unexpected {self.peek()[1]!r} in {self.path!r}")  # type: ignore[index]

    def expression(self) -> Callable[[Variables], Collection]:
        terms = [self.term(relative=False)]
        while (token := self.peek()) and token[1] == "|":
            self.take("|")
            terms.append(self.term(relative=False))
        if len(terms) == 1:
            single = terms[0]
            return lambda variables: single([], variables)
        return lambda variables: _distinct([item for term in terms for item in term([], variables)])

    def term(self, *, relative: bool) -> _Step:
        steps: list[_Step] = []
        kind, value = self.take()
        if kind == "variable":
            steps.append(_root_variable(value[1:]))
        elif kind == "name" and value not in _KEYWORDS:
            if relative:
                steps.append(self.navigation(value))
            elif value[:1].isupper():
                steps.append(_resource_root(value))
            else:
                raise SelectorError(
                    f"selector roots must be a resource type or variable: {value!r}"
                )
        else:
            raise SelectorError(f"unexpected {value!r} in {self.path!r}")
        while (token := self.peek()) and token[1] in {".", "["}:
            if token[1] == "[":
                self.take("[")
                index_kind, index = self.take()
                if index_kind != "number" or "." in index:
                    raise SelectorError("indexes must be integers")
                self.take("]")
                steps.append(_index(int(index)))
                continue
            self.take(".")
            name_kind, name = self.take()
            if name_kind != "name":
                raise SelectorError(f"expected a field or function after '.' in {self.path!r}")
            if (following := self.peek()) and following[1] == "(":
                steps.append(self.function(name, steps))
            else:
                steps.append(self.navigation(name))
        return _chain(steps)

    def navigation(self, name: str) -> _Step:
        return _Field(name)

    def function(self, name: str, steps: list[_Step]) -> _Step:
        if name not in _FUNCTIONS:
            raise SelectorError(f"unsupported selector function: {name}()")
        self.take("(")
        if name == "where":
            condition = self.condition()
            self.take(")")
            return lambda focus, variables: [item for item in focus if condition([item], variables)]
        if name == "ofType":
            kind, type_name = self.take()
            if kind != "name":
                raise SelectorError("ofType() needs a type name")
            self.take(")")
            return _of_type(type_name, steps)
        self.take(")")
        if name == "first":
            return lambda focus, _variables: focus[:1]
        if name == "last":
            return lambda focus, _variables: focus[-1:]
        if name == "count":
            return lambda focus, _variables: [len(focus)]
        return lambda focus, _variables: _distinct(focus)

    def condition(self) -> Callable[[Collection, Variables], bool]:
        clauses = [self.conjunction()]
        while (token := self.peek()) and token[1] == "or":
            self.take("or")
            clauses.append(self.conjunction())
        return lambda focus, variables: any(clause(focus, variables) for clause in clauses)

    def conjunction(self) -> Callable[[Collection, Variables], bool]:
        comparisons = [self.comparison()]
        while (token := self.peek()) and token[1] == "and":
            self.take("and")
            comparisons.append(self.comparison())
        return lambda focus, variables: all(item(focus, variables) for item in comparisons)

    def comparison(self) -> Callable[[Collection, Variables], bool]:
        left = self.term(relative=True)
        operator = self.take()[1]
        if operator not in {"=", "!="}:
            raise SelectorError(f"unsupported operator {operator!r} in {self.path!r}")
        right = self.literal()
        equal = operator == "="

        def compare(focus: Collection, variables: Variables) -> bool:
            values = left(focus, variables)
            expected = right(variables)
            found = any(_same(value, expected) for value in values)
            return found if equal else bool(values) and not found

        return compare

    def literal(self) -> Callable[[Variables], Any]:
        kind, value = self.take()
        if kind == "string":
            text = re.sub(r"\\(.)", r"\1", value[1:-1])
            return lambda _variables: text
        if kind == "number":
            number = float(value) if "." in value else int(value)
            return lambda _variables: number
        if kind == "name" and value in {"true", "false"}:
            flag = value == "true"
            return lambda _variables: flag
        if kind == "variable":
            name = value[1:]
            return lambda variables: _variable(variables, name)
        raise SelectorError(f"expected a literal in {self.path!r}")


def _tokenize(path: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    position = 0
    while position < len(path):
        if path[position:].strip() == "":
            break
        match = _TOKEN.match(path, position)
        if match is None or match.end() == position:
            raise SelectorError(f"unsupported syntax at {path[position:]!r}")
        kind = match.lastgroup
        assert kind is not None
        tokens.append((kind, match.group(kind)))
        position = match.end()
    if not tokens:
        raise SelectorError("empty selector")
    return tokens


def _chain(steps: Sequence[_Step]) -> _Step:
    def run(focus: Collection, variables: Variables) -> Collection:
        for step in steps:
            focus = step(focus, variables)
        return focus

    return run


def _variable(variables: Variables, name: str) -> Any:
    if name not in variables:
        raise SelectorError(f"unknown selector variable: %{name}")
    return variables[name]


def _root_variable(name: str) -> _Step:
    return lambda _focus, variables: _as_collection(_variable(variables, name))


def _resource_root(resource_type: str) -> _Step:
    def run(_focus: Collection, variables: Variables) -> Collection:
        return [
            resource
            for resource in _as_collection(_variable(variables, "resources"))
            if isinstance(resource, Mapping) and resource.get("resourceType") == resource_type
        ]

    return run


def _as_collection(value: Any) -> Collection:
    if value is None:
        return []
    if isinstance(value, list | tuple):
        return [item for item in value if item is not None]
    return [value]


def _navigate(focus: Collection, name: str) -> Collection:
    found: Collection = []
    for item in focus:
        if not isinstance(item, Mapping):
            continue
        if name in item:
            found.extend(_as_collection(item[name]))
            continue
        choices = [
            value
            for key, value in item.items()
            if key.startswith(name) and key[len(name) : len(name) + 1].isupper()
        ]
        if len(choices) == 1:
            found.extend(_as_collection(choices[0]))
    return found


class _Field:
    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __call__(self, focus: Collection, _variables: Variables) -> Collection:
        return _navigate(focus, self.name)


def _of_type(type_name: str, steps: list[_Step]) -> _Step:
    if steps and isinstance(steps[-1], _Field):
        # A choice element such as ``value.ofType(Quantity)`` reads ``valueQuantity``.
        key = steps.pop().name + type_name[:1].upper() + type_name[1:]  # type: ignore[attr-defined]
        return lambda focus, _variables: _navigate_exact(focus, key)
    return lambda focus, _variables: [
        item
        for item in focus
        if isinstance(item, Mapping) and item.get("resourceType") == type_name
    ]


def _navigate_exact(focus: Collection, key: str) -> Collection:
    return [
        value
        for item in focus
        if isinstance(item, Mapping) and key in item
        for value in _as_collection(item[key])
    ]


def _index(index: int) -> _Step:
    return lambda focus, _variables: focus[index : index + 1] if index >= 0 else []


def _distinct(focus: Collection) -> Collection:
    unique: Collection = []
    for item in focus:
        if not any(_same(item, seen) for seen in unique):
            unique.append(item)
    return unique


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return bool(left == right)
