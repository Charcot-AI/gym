"""Resolve a closed set of versioned R5 terminology resources."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from charcot_gym.fhir_validation import require_valid_resource


class Coding(BaseModel):
    """A code bound to an exact local system version."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    system: str = Field(min_length=1)
    version: str = Field(min_length=1)
    code: str = Field(min_length=1)
    display: str | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        """Return the identity independently of display text."""
        return self.system, self.version, self.code


def canonical(resource: dict[str, Any]) -> str:
    """Get the exact local canonical key of a versioned resource."""
    url, version = resource.get("url"), resource.get("version")
    if not all(isinstance(value, str) and value and "|" not in value for value in (url, version)):
        raise ValueError("A resource must have a URL and an explicit version")
    return f"{url}|{version}"


@dataclass(frozen=True)
class Translation:
    """A local ConceptMap target with its declared relationship."""

    target: Coding
    relationship: str


class Terminology:
    """Index complete CodeSystems, explicit ValueSets and unconditional ConceptMaps."""

    def __init__(self, resources: Iterable[dict[str, Any]]) -> None:
        catalogs: dict[str, dict[str, Any]] = {}
        self._parents: dict[tuple[str, str, str], str | None] = {}
        self._sets: dict[str, set[tuple[str, str, str]]] = {}
        self._maps: dict[str, dict[tuple[str, str, str], list[Translation]]] = {}
        for resource in resources:
            require_valid_resource(resource)
            key = canonical(resource)
            if key in catalogs:
                raise ValueError(f"Duplicate terminology resource: {key}")
            if resource["resourceType"] not in {"CodeSystem", "ValueSet", "ConceptMap"}:
                raise ValueError("Expected a terminology resource")
            catalogs[key] = resource
            if resource["resourceType"] == "CodeSystem":
                if resource["content"] not in {"complete", "fragment"}:
                    raise ValueError("Expected a locally enumerated CodeSystem")
                self._add_concepts(resource, resource.get("concept", []))
        for key, resource in catalogs.items():
            if resource["resourceType"] == "ValueSet":
                compose = resource.get("compose", {})
                if not compose.get("include") or compose.get("exclude") or "expansion" in resource:
                    raise ValueError("Expected a ValueSet with explicit local includes")
                members: set[tuple[str, str, str]] = set()
                for include in compose["include"]:
                    if set(include) != {"system", "version", "concept"} or not include["concept"]:
                        raise ValueError("ValueSet includes must enumerate versioned codes")
                    for concept in include["concept"]:
                        coding = Coding(
                            system=include["system"],
                            version=include["version"],
                            code=concept["code"],
                        )
                        self.require_code(coding)
                        members.add(coding.key)
                self._sets[key] = members
            elif resource["resourceType"] == "ConceptMap":
                self._maps[key] = self._compile_map(resource)

    def _add_concepts(
        self, resource: dict[str, Any], concepts: list[dict[str, Any]], parent: str | None = None
    ) -> None:
        for concept in concepts:
            key = (resource["url"], resource["version"], concept["code"])
            if key in self._parents:
                raise ValueError(f"Duplicate terminology code: {key[2]}")
            self._parents[key] = parent
            children = concept.get("concept", [])
            if children and resource.get("hierarchyMeaning") != "is-a":
                raise ValueError("Nested concepts must declare an is-a hierarchy")
            self._add_concepts(resource, children, concept["code"])

    def _compile_map(
        self, resource: dict[str, Any]
    ) -> dict[tuple[str, str, str], list[Translation]]:
        index: dict[tuple[str, str, str], list[Translation]] = {}
        for group in resource.get("group", []):
            if group.get("unmapped"):
                raise ValueError("ConceptMap fallbacks are not supported")
            try:
                source, source_version = group.get("source", "").rsplit("|", 1)
                target, target_version = group.get("target", "").rsplit("|", 1)
            except ValueError as error:
                raise ValueError("ConceptMap groups must pin both system versions") from error
            for element in group["element"]:
                if "valueSet" in element or "code" not in element:
                    raise ValueError("ConceptMap sources must name a code")
                origin = Coding(system=source, version=source_version, code=element["code"])
                self.require_code(origin)
                for entry in element.get("target", []):
                    if "code" not in entry or set(entry) - {
                        "code",
                        "display",
                        "relationship",
                        "comment",
                    }:
                        raise ValueError("ConceptMap targets must be unconditional codes")
                    result = Coding(system=target, version=target_version, code=entry["code"])
                    self.require_code(result)
                    index.setdefault(origin.key, []).append(
                        Translation(result, entry["relationship"])
                    )
        return index

    def require_code(self, coding: Coding) -> None:
        """Reject a code outside the pinned local catalog."""
        if coding.key not in self._parents:
            raise ValueError(f"Unknown local coding: {coding.key}")

    def member_of(self, value_set: str, coding: Coding) -> bool:
        """Test membership by system, version and code."""
        if value_set not in self._sets:
            raise ValueError("Unknown versioned ValueSet")
        return coding.key in self._sets[value_set]

    def subsumes(self, ancestor: Coding, child: Coding) -> bool:
        """Check reflexive subsumption in a single system version."""
        self.require_code(ancestor)
        self.require_code(child)
        if (ancestor.system, ancestor.version) != (child.system, child.version):
            return False
        code: str | None = child.code
        while code is not None:
            if code == ancestor.code:
                return True
            code = self._parents[(child.system, child.version, code)]
        return False

    def translate(self, concept_map: str, source: Coding) -> tuple[Translation, ...]:
        """Look up explicit targets without inferring equivalence."""
        if concept_map not in self._maps:
            raise ValueError("Unknown versioned ConceptMap")
        return tuple(self._maps[concept_map].get(source.key, ()))
