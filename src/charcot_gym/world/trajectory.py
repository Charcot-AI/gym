"""Execute flat R5 actions with after-end dependencies and completion predicates.

Bind actions to exact ActivityDefinition canonicals. A timing repeat runs once per
whole hour or day for the positive integer in the max_repeats extension.
Applicability checks use completed:<action-id> or skipped:<action-id>.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from graphlib import CycleError, TopologicalSorter
from random import Random
from typing import Any, Protocol

from charcot_gym.fhir_validation import require_valid_resource
from charcot_gym.world.physiology import QuantitySample
from charcot_gym.world.terminology import Coding, Terminology, canonical

_EXTENSIONS = "https://charcot.ai/gym/StructureDefinition/"
MAX_REPEATS = _EXTENSIONS + "max_repeats"
ACTIVITY_HANDLER = _EXTENSIONS + "activity-handler"
SAMPLE_RANGE = _EXTENSIONS + "sample-range"
CONDITION_LANGUAGE = "text/x-charcot-condition"


class Activity(Protocol):
    """A registered activity bound to its loaded configuration."""

    def __call__(self, *, at: datetime, rng: Random) -> dict[str, Any]:
        """Emit a resource at the given time using the action's random stream."""
        ...


def _sample(
    resource: dict[str, Any], extensions: dict[str, dict[str, Any]], terminology: Terminology
) -> Activity:
    codings = resource.get("code", {}).get("coding", [])
    if resource.get("kind") != "ServiceRequest" or len(codings) != 1:
        raise ValueError("Quantity sampling requires a ServiceRequest and one coding")
    coding = Coding.model_validate(codings[0])
    terminology.require_code(coding)
    config = QuantitySample.model_validate(
        {"coding": coding, "bounds": _extension_value(extensions, SAMPLE_RANGE, "valueRange")}
    )
    return config.observe


_ACTIVITY_HANDLERS = {"sample-quantity": _sample}


def _extensions(resource: dict[str, Any], allowed: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for extension in resource.get("extension", []):
        url = extension["url"]
        if url not in allowed or url in result:
            raise ValueError("Unsupported or duplicate definition extension")
        result[url] = extension
    return result


def _extension_value(extensions: dict[str, dict[str, Any]], url: str, element: str) -> Any:
    extension = extensions.get(url, {})
    if set(extension) != {"url", element}:
        raise ValueError(f"Expected {url.rsplit('/', 1)[-1]} with {element}")
    return extension[element]


class ActivityCatalog:
    """Bind versioned ActivityDefinitions to registered simulation handlers."""

    def __init__(self, definitions: Iterable[dict[str, Any]], terminology: Terminology) -> None:
        self._activities: dict[str, Activity] = {}
        for resource in definitions:
            require_valid_resource(resource)
            if resource["resourceType"] != "ActivityDefinition" or set(resource) - {
                "resourceType",
                "id",
                "url",
                "version",
                "name",
                "title",
                "status",
                "description",
                "kind",
                "code",
                "extension",
            }:
                raise ValueError("Unsupported ActivityDefinition elements")
            key = canonical(resource)
            if key in self._activities:
                raise ValueError(f"Duplicate activity: {key}")
            extensions = _extensions(resource, {ACTIVITY_HANDLER, SAMPLE_RANGE})
            handler = _extension_value(extensions, ACTIVITY_HANDLER, "valueCode")
            if handler not in _ACTIVITY_HANDLERS:
                raise ValueError("Unknown activity handler")
            self._activities[key] = _ACTIVITY_HANDLERS[handler](resource, extensions, terminology)

    def resolve(self, reference: str) -> Activity:
        """Resolve an activity without looking outside the pinned catalog."""
        if reference not in self._activities:
            raise ValueError(f"Unknown versioned activity: {reference}")
        return self._activities[reference]


@dataclass(frozen=True)
class _Action:
    id: str
    activity: str
    prerequisites: tuple[str, ...]
    conditions: tuple[tuple[str, bool], ...]
    max_repeats: int
    period: timedelta


def _schedule(action: dict[str, Any]) -> tuple[int, timedelta]:
    extensions = _extensions(action, {MAX_REPEATS})
    timing = action.get("timingTiming")
    if timing is None and not extensions:
        return 1, timedelta(0)
    limit = _extension_value(extensions, MAX_REPEATS, "valuePositiveInt")
    if type(limit) is not int or limit <= 0:
        raise ValueError("max_repeats must be a positive integer")
    if not isinstance(timing, dict) or set(timing) != {"repeat"}:
        raise ValueError("A recurrent action must declare timingTiming.repeat")
    repeat = timing["repeat"]
    if (
        set(repeat) != {"frequency", "period", "periodUnit"}
        or type(repeat["frequency"]) is not int
        or repeat["frequency"] != 1
        or repeat["periodUnit"] not in {"h", "d"}
        or type(repeat["period"]) is not int
        or repeat["period"] <= 0
    ):
        raise ValueError(
            "Repetition requires one execution per positive whole hour or day interval"
        )
    period = timedelta(**{{"h": "hours", "d": "days"}[repeat["periodUnit"]]: repeat["period"]})
    return limit, period


def _compile_action(action: dict[str, Any], activities: ActivityCatalog) -> _Action:
    if (
        set(action)
        - {
            "id",
            "title",
            "description",
            "definitionCanonical",
            "relatedAction",
            "condition",
            "timingTiming",
            "extension",
        }
        or not action.get("id")
        or not action.get("definitionCanonical")
    ):
        raise ValueError("An action must reference an activity and use supported action elements")
    activities.resolve(action["definitionCanonical"])
    prerequisites: list[str] = []
    for relation in action.get("relatedAction", []):
        if set(relation) != {"targetId", "relationship"} or relation["relationship"] != "after-end":
            raise ValueError("Only after-end dependencies without offsets are supported")
        prerequisites.append(relation["targetId"])
    conditions: list[tuple[str, bool]] = []
    for condition in action.get("condition", []):
        expression = condition.get("expression", {})
        if (
            set(condition) != {"kind", "expression"}
            or condition["kind"] != "applicability"
            or set(expression) != {"language", "expression"}
            or expression["language"] != CONDITION_LANGUAGE
        ):
            raise ValueError("Unsupported action condition")
        operator, _, source = expression["expression"].partition(":")
        if operator not in {"completed", "skipped"} or not source:
            raise ValueError("Expected a completed or skipped action condition")
        conditions.append((source, operator == "completed"))
    limit, period = _schedule(action)
    return _Action(
        action["id"],
        action["definitionCanonical"],
        tuple(prerequisites),
        tuple(conditions),
        limit,
        period,
    )


@dataclass(frozen=True)
class PlanDefinition:
    """A compiled PlanDefinition with an acyclic action graph."""

    reference: str
    _actions: tuple[_Action, ...]

    @classmethod
    def compile(cls, resource: dict[str, Any], activities: ActivityCatalog) -> "PlanDefinition":
        """Reject unsupported definitions, unresolved dependencies and cycles."""
        require_valid_resource(resource)
        if (
            resource["resourceType"] != "PlanDefinition"
            or set(resource)
            - {
                "resourceType",
                "id",
                "url",
                "version",
                "name",
                "title",
                "status",
                "description",
                "action",
            }
            or not resource.get("action")
        ):
            raise ValueError("Expected a PlanDefinition with supported actions")
        actions: dict[str, _Action] = {}
        graph: dict[str, tuple[str, ...]] = {}
        for item in resource["action"]:
            action = _compile_action(item, activities)
            if action.id in actions:
                raise ValueError("Duplicate plan action ID")
            actions[action.id] = action
            graph[action.id] = (*action.prerequisites, *(source for source, _ in action.conditions))
        if any(source not in actions for sources in graph.values() for source in sources):
            raise ValueError("Plan dependency does not resolve")
        try:
            order = tuple(TopologicalSorter(graph).static_order())
        except CycleError as error:
            raise ValueError(
                "Plan actions must not contain cycles; use bounded repetition"
            ) from error
        return cls(canonical(resource), tuple(actions[key] for key in order))


@dataclass(frozen=True)
class Event:
    """An internal simulated occurrence, not a wire or storage format."""

    action: str
    repetition: int
    at: datetime
    resource: Mapping[str, Any]


@dataclass(frozen=True)
class Timeline:
    """A deterministic sequence of internal physiological occurrences."""

    start: datetime
    events: tuple[Event, ...]


def simulate(
    plan: PlanDefinition, activities: ActivityCatalog, *, seed: int, clock: datetime
) -> Timeline:
    """Execute enabled actions in dependency order using separate seeded streams."""
    if clock.utcoffset() is None:
        raise ValueError("Simulation requires a timezone-aware clock")
    clock = clock.astimezone(UTC)
    completed: dict[str, datetime] = {}
    resolved: dict[str, datetime] = {}
    events: list[Event] = []
    for action in plan._actions:
        at = max(
            (
                resolved[source]
                for source in (*action.prerequisites, *(source for source, _ in action.conditions))
            ),
            default=clock,
        )
        if any(source not in completed for source in action.prerequisites) or any(
            (source in completed) != required for source, required in action.conditions
        ):
            resolved[action.id] = at
            continue
        activity = activities.resolve(action.activity)
        rng = Random(f"{seed}:{action.id}")
        for repetition in range(action.max_repeats):
            instant = at + action.period * repetition
            events.append(Event(action.id, repetition + 1, instant, activity(at=instant, rng=rng)))
        resolved[action.id] = completed[action.id] = events[-1].at
    return Timeline(clock, tuple(sorted(events, key=lambda event: event.at)))
