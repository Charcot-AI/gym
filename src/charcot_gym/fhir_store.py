"""Deterministic in-memory storage for the supported FHIR R5 resource shapes."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from hashlib import sha256
from typing import Any
from urllib.parse import urlsplit

from charcot_gym.fhir_validation import (
    REFERENCE_PATTERN,
    FHIRValidationError,
    ReferenceCheck,
    require_valid_resource,
)

SHARED_REFERENCE_TYPES = frozenset(
    {
        "InsurancePlan",
        "Location",
        "Medication",
        "Organization",
        "Practitioner",
        "PractitionerRole",
    }
)
CANONICAL_REFERENCE_TYPES = frozenset(
    {
        "ActivityDefinition",
        "CodeSystem",
        "ConceptMap",
        "PlanDefinition",
        "Questionnaire",
        "ValueSet",
    }
)

PANEL_REFERENCE_TYPES = frozenset({"Citation", "Evidence"})

_READ_ONLY_ARTIFACT_TYPES = (
    CANONICAL_REFERENCE_TYPES | PANEL_REFERENCE_TYPES | {"StructureDefinition"}
)
_AGENT_WRITABLE_TYPES = {
    "Patient",
    "Observation",
    "Condition",
    "Encounter",
    "Appointment",
    "DocumentReference",
    "DiagnosticReport",
    "Coverage",
    "MedicationAdministration",
    "ServiceRequest",
    "MedicationRequest",
    "Communication",
    "Provenance",
    "AllergyIntolerance",
    "MedicationStatement",
    "QuestionnaireResponse",
    "ClaimResponse",
    "Claim",
    "Task",
    "Invoice",
    "ClinicalImpression",
    "Device",
    "DeviceUsage",
    "Procedure",
    "Immunization",
    "FamilyMemberHistory",
} | SHARED_REFERENCE_TYPES
SUPPORTED_TYPES = _AGENT_WRITABLE_TYPES | _READ_ONLY_ARTIFACT_TYPES
REQUIRED_FIELDS = {
    "Patient": (),
    "Observation": ("status", "code", "subject"),
    "Condition": ("subject", "code"),
    "Encounter": ("status", "class"),
    "Appointment": ("status", "participant"),
    "DocumentReference": ("status", "content"),
    "Coverage": ("status", "kind", "beneficiary"),
    "MedicationAdministration": ("status", "medication", "subject"),
    "MedicationStatement": ("status", "medication", "subject"),
    "QuestionnaireResponse": ("status", "subject"),
    "ClaimResponse": ("status", "type", "use", "patient", "outcome"),
    "Claim": ("status", "type", "use", "patient"),
    "Task": ("status", "intent"),
    "Invoice": ("status",),
    "ServiceRequest": ("status", "intent", "subject", "code"),
    "MedicationRequest": ("status", "intent", "medication", "subject"),
    "Communication": ("status",),
    "Provenance": ("target", "recorded"),
    "AllergyIntolerance": ("patient",),
    "ClinicalImpression": ("status", "subject"),
    "Device": ("type",),
    "DeviceUsage": ("status", "patient", "device"),
    "Procedure": ("status", "subject"),
    "Immunization": ("status", "vaccineCode", "patient", "occurrenceDateTime"),
    "FamilyMemberHistory": ("status", "patient", "relationship"),
}
PATIENT_REFERENCE_FIELDS = {
    "Observation": "subject",
    "Condition": "subject",
    "Encounter": "subject",
    "DocumentReference": "subject",
    "DiagnosticReport": "subject",
    "MedicationAdministration": "subject",
    "MedicationStatement": "subject",
    "QuestionnaireResponse": "subject",
    "Coverage": "beneficiary",
    "Claim": "patient",
    "ClaimResponse": "patient",
    "Task": "for",
    "Invoice": "subject",
    "ServiceRequest": "subject",
    "MedicationRequest": "subject",
    "AllergyIntolerance": "patient",
    "Communication": "subject",
    "ClinicalImpression": "subject",
    "DeviceUsage": "patient",
    "Procedure": "subject",
    "Immunization": "patient",
    "FamilyMemberHistory": "patient",
}
SUBJECT_SEARCH_TYPES = {
    "ClinicalImpression",
    "DiagnosticReport",
    "ServiceRequest",
    "MedicationRequest",
    "Observation",
    "Condition",
    "Encounter",
    "DocumentReference",
    "MedicationAdministration",
    "Communication",
    "MedicationStatement",
    "QuestionnaireResponse",
    "Procedure",
}
DATE_FIELDS = {
    "Observation": (("effectiveDateTime",),),
    "Encounter": (("actualPeriod", "start"),),
    "Condition": (("recordedDate",),),
    "DocumentReference": (("date",),),
    "DiagnosticReport": (("effectiveDateTime",), ("issued",)),
    "MedicationAdministration": (
        ("occurenceDateTime",),
        ("occurencePeriod", "start"),
    ),
    "ServiceRequest": (("authoredOn",),),
    "MedicationRequest": (("authoredOn",),),
    "Communication": (("sent",),),
    "Provenance": (("recorded",),),
    "MedicationStatement": (("effectiveDateTime",),),
    "QuestionnaireResponse": (("authored",),),
    "Claim": (("created",),),
    "DeviceUsage": (("dateAsserted",), ("timingDateTime",)),
    "Procedure": (("occurrenceDateTime",), ("occurrencePeriod", "start")),
    "Immunization": (("occurrenceDateTime",),),
    "FamilyMemberHistory": (("date",),),
}
SUPPORTED_SEARCH_PARAMETERS = {
    "subject",
    "patient",
    "code",
    "date",
    "status",
    "clinical-status",
    "encounter",
    "_sort",
    "_count",
}
DATE_FILTER_PATTERN = re.compile(
    r"^(?:(eq|ge|le|gt|lt))?(\d{4}-\d{2}-\d{2})"
    r"(?:T(\d{2}:\d{2}:\d{2})(Z|[+-]\d{2}:\d{2})?)?$"
)
_STORE_TEMPLATE_CACHE_SIZE = 2048


def _collection_bundle(resources: Iterable[dict[str, Any]]) -> dict[str, Any]:
    return {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [{"resource": resource} for resource in resources],
    }


def _reject_read_only_artifact(resource_type: object) -> None:
    if isinstance(resource_type, str) and resource_type in _READ_ONLY_ARTIFACT_TYPES:
        raise FHIRValidationError(
            [
                {
                    "severity": "error",
                    "code": "forbidden",
                    "diagnostics": "Definition and terminology artifacts are read-only.",
                    "expression": ["resource.resourceType"],
                }
            ]
        )


class SharedReferences:
    """Index trusted pack references without adding them to a store's readable state."""

    def __init__(self, resources: Iterable[dict[str, Any]]) -> None:
        self.ids: set[tuple[str, str]] = set()
        self._urls: set[tuple[str, str]] = set()
        for resource in resources:
            kind, resource_id = resource.get("resourceType"), resource.get("id")
            if not isinstance(kind, str):
                continue
            if kind in SHARED_REFERENCE_TYPES | CANONICAL_REFERENCE_TYPES and isinstance(
                resource_id, str
            ):
                self.ids.add((kind, resource_id))
            if kind in CANONICAL_REFERENCE_TYPES and isinstance(url := resource.get("url"), str):
                self._urls.add((kind, url))
                if isinstance(version := resource.get("version"), str):
                    self._urls.add((kind, f"{url}|{version}"))

    def resolves_canonical(self, store: FHIRStore, reference: str, targets: frozenset[str]) -> bool:
        """Match only local canonical URLs, with an exact version when supplied."""
        url, has_version, version = reference.partition("|")
        return any(
            (kind, reference) in self._urls
            or any(
                resource.get("url") == url
                and (not has_version or resource.get("version") == version)
                for resource in store.search(kind)
            )
            for kind in targets
        )


class FHIRStore:
    """Store isolated resource copies and validate local resource references."""

    def __init__(
        self,
        bundle: dict[str, Any],
        seed: int = 0,
        *,
        shared_resources: Iterable[dict[str, Any]] | None = None,
    ) -> None:
        if bundle.get("resourceType") != "Bundle":
            raise ValueError("FHIR store must be seeded with a Bundle")
        self._seed = seed
        self._resources: dict[tuple[str, str], dict[str, Any]] = {}
        self._counters: dict[str, int] = {}
        self._reserved_ids: set[tuple[str, str]] = set()
        self._event_updates: set[tuple[str, str]] = set()
        entries = bundle.get("entry", [])
        if not isinstance(entries, list):
            raise ValueError("Bundle.entry must be a list")
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("resource"), dict):
                raise ValueError("Bundle entries must contain a resource")
            resource = deepcopy(entry["resource"])
            resource_type = resource.get("resourceType")
            if resource_type not in SUPPORTED_TYPES:
                raise ValueError(f"unsupported FHIR resource type: {resource_type}")
            resource_id = resource.get("id")
            if not isinstance(resource_id, str) or not resource_id:
                resource_id = self._next_id(str(resource_type))
                resource["id"] = resource_id
            key = (str(resource_type), resource_id)
            if key in self._resources:
                raise ValueError(f"duplicate resource: {resource_type}/{resource_id}")
            self._resources[key] = resource
        self._shared = SharedReferences(shared_resources if shared_resources is not None else ())
        for resource in self._resources.values():
            require_valid_resource(resource, check_reference=self._check_reference)
            self._validate(resource)

    @staticmethod
    def from_template(
        bundle: dict[str, Any],
        seed: int = 0,
        *,
        shared_resources: Iterable[dict[str, Any]] | None = None,
    ) -> FHIRStore:
        """Start an isolated episode from a validated JSON bundle template."""
        entries = bundle.get("entry", [])
        if not isinstance(entries, list):
            return FHIRStore(bundle, seed, shared_resources=shared_resources)
        template_seed = (
            seed
            if any(
                not isinstance(entry, dict)
                or not isinstance(resource := entry.get("resource"), dict)
                or not isinstance(resource.get("id"), str)
                or not resource["id"]
                for entry in entries
            )
            else 0
        )
        payload = json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode()
        context = (
            json.dumps(list(shared_resources), sort_keys=True, separators=(",", ":")).encode()
            if shared_resources is not None
            else None
        )
        store = deepcopy(
            _validated_template(sha256(payload).digest(), context, payload, template_seed)
        )
        store.reseed(seed)
        return store

    def reseed(self, seed: int) -> None:
        """Change the namespace for future IDs without changing existing resources."""
        self._seed = seed

    def snapshot(self) -> dict[str, Any]:
        """Return a detached FHIR collection bundle."""
        return _collection_bundle(deepcopy(resource) for resource in self._resources.values())

    @contextmanager
    def _atomic_write(self) -> Iterator[None]:
        resources, counters = self._resources.copy(), self._counters.copy()
        try:
            yield
        except BaseException:
            self._resources, self._counters = resources, counters
            raise

    def _canonical_snapshot(self) -> str:
        return json.dumps(
            _collection_bundle(self._resources.values()),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

    def search(
        self, resource_type: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Search a resource type using supported simple parameters."""
        if resource_type not in SUPPORTED_TYPES:
            raise ValueError(f"unsupported FHIR resource type: {resource_type}")
        filters = {
            name: value for name, value in (params or {}).items() if not _empty_filter(value)
        }
        invalid_params = set(filters) - SUPPORTED_SEARCH_PARAMETERS
        if invalid_params:
            name = sorted(invalid_params)[0]
            supported = ", ".join(sorted(SUPPORTED_SEARCH_PARAMETERS))
            raise ValueError(
                f"OperationOutcome: unsupported search parameter {name!r}. "
                f"Supported parameters: {supported}."
            )
        sort_value = filters.pop("_sort", None)
        if sort_value not in {None, "date", "-date"}:
            raise ValueError("_sort must be either 'date' or '-date'.")
        count = filters.pop("_count", None)
        if count is not None and (
            not isinstance(count, int) or isinstance(count, bool) or count < 0
        ):
            raise ValueError("_count must be a non-negative integer.")

        results = []
        for (kind, _), resource in sorted(self._resources.items()):
            if kind != resource_type:
                continue
            if all(
                self._matches_param(resource_type, resource, name, value)
                for name, value in filters.items()
            ):
                results.append(deepcopy(resource))
        if sort_value is not None:
            results = _sort_by_date(results, resource_type, descending=sort_value == "-date")
        if count is not None:
            results = results[:count]
        return results

    def read(self, resource_type: str, resource_id: str) -> dict[str, Any]:
        """Return a copy isolated from the store."""
        try:
            return deepcopy(self._resources[(resource_type, resource_id)])
        except KeyError as error:
            raise ValueError(f"resource not found: {resource_type}/{resource_id}") from error

    def create(
        self, resource: dict[str, Any], *, check_reference: ReferenceCheck | None = None
    ) -> dict[str, Any]:
        """Validate and store a copy with a deterministic id."""
        candidate = deepcopy(resource)
        resource_type = candidate.get("resourceType")
        _reject_read_only_artifact(resource_type)
        require_valid_resource(candidate, check_reference=check_reference or self._check_reference)
        if resource_type not in _AGENT_WRITABLE_TYPES:
            raise ValueError(f"unsupported FHIR resource type: {resource_type}")
        resource_id = candidate.get("id")
        self._validate(candidate)
        if resource_type == "Device" and isinstance(resource_id, str) and resource_id:
            if (resource_type, resource_id) in self._resources or (
                resource_type,
                resource_id,
            ) in self._reserved_ids:
                raise ValueError(f"duplicate resource: {resource_type}/{resource_id}")
        else:
            resource_id = self._next_id(str(resource_type))
        candidate["id"] = resource_id
        self._resources[(str(resource_type), candidate["id"])] = candidate
        return deepcopy(candidate)

    def update(
        self,
        resource_type: str,
        resource_id: str,
        resource: dict[str, Any],
        *,
        check_reference: ReferenceCheck | None = None,
    ) -> dict[str, Any]:
        """Replace a resource after type, shape, and reference validation."""
        candidate = deepcopy(resource)
        _reject_read_only_artifact(resource_type)
        _reject_read_only_artifact(candidate.get("resourceType"))
        require_valid_resource(candidate, check_reference=check_reference or self._check_reference)
        key = (resource_type, resource_id)
        if key not in self._resources:
            raise ValueError(f"resource not found: {resource_type}/{resource_id}")
        if candidate.get("resourceType") != resource_type:
            raise ValueError("resourceType does not match the target")
        candidate["id"] = resource_id
        self._validate(candidate)
        self._resources[key] = candidate
        return deepcopy(candidate)

    def reserve_event_ids(self, resources: Iterable[dict[str, Any]]) -> None:
        """Keep future event resource IDs out of the agent's allocation namespace.

        An event resource whose ID is already stored, or appears in an earlier event,
        replaces that resource when the event arrives, so events can change existing records.
        """
        for resource in resources:
            if resource_id := resource.get("id"):
                key = (resource["resourceType"], resource_id)
                if key in self._resources:
                    self._event_updates.add(key)
                else:
                    self._reserved_ids.add(key)

    def add_event_resources(self, resources: Iterable[dict[str, Any]]) -> None:
        """Insert trusted event resources together so references can resolve within the event."""
        resources = tuple(deepcopy(resource) for resource in resources)
        with self._atomic_write():
            for resource in resources:
                self._validate(resource)
                kind, resource_id = resource["resourceType"], resource.get("id")
                if resource_id is None:
                    resource_id = resource["id"] = self._next_id(kind)
                key = (kind, resource_id)
                if key in self._resources and key not in self._event_updates | self._reserved_ids:
                    raise ValueError(f"duplicate event resource: {kind}/{resource_id}")
                self._resources[kind, resource_id] = resource
            for resource in resources:
                require_valid_resource(resource, check_reference=self._check_reference)

    def add_panel_references(self, resources: Iterable[dict[str, Any]]) -> None:
        """Insert trusted Evidence and Citation resources shared by a whole panel."""
        for resource in resources:
            kind, resource_id = resource.get("resourceType"), resource.get("id")
            if kind not in PANEL_REFERENCE_TYPES or not isinstance(resource_id, str):
                raise ValueError(f"unsupported panel reference: {kind}/{resource_id}")
            require_valid_resource(resource)
            self._resources[kind, resource_id] = deepcopy(resource)

    def _next_id(self, resource_type: str) -> str:
        counter = self._counters.get(resource_type, 0)
        while True:
            counter += 1
            resource_id = f"{resource_type.lower()}-{self._seed}-{counter}"
            key = (resource_type, resource_id)
            if key not in self._resources and key not in self._reserved_ids:
                self._counters[resource_type] = counter
                return resource_id

    def _validate(self, resource: dict[str, Any]) -> None:
        resource_type = resource.get("resourceType")
        if resource_type not in SUPPORTED_TYPES:
            raise ValueError(f"unsupported FHIR resource type: {resource_type}")
        for field in REQUIRED_FIELDS.get(str(resource_type), ()):
            if field not in resource:
                raise ValueError(f"{resource_type}.{field} is required")
        if resource_type == "Observation" and not any(
            field in resource
            for field in (
                "valueCodeableConcept",
                "valueQuantity",
                "valueString",
                "valueInteger",
            )
        ):
            raise ValueError("Observation requires a value[x] field")
        if resource_type in {"Observation", "Condition"} and not _has_code(resource.get("code")):
            raise ValueError(f"{resource_type}.code must contain a coding")

    def _check_reference(
        self, reference: str, field_targets: tuple[str, ...], canonical: bool
    ) -> None:
        if not canonical and not self._resolves_reference(reference, field_targets):
            raise ValueError(f"reference does not resolve: {reference}")

    def _resolves_reference(self, reference: str, field_targets: tuple[str, ...]) -> bool:
        if match := REFERENCE_PATTERN.fullmatch(reference):
            key = (match.group(1), match.group(2))
            return key in self._resources or (
                key[0] in SHARED_REFERENCE_TYPES and key in self._shared.ids
            )
        targets = CANONICAL_REFERENCE_TYPES
        if field_targets and "Resource" not in field_targets:
            targets = targets.intersection(field_targets)
        return bool(urlsplit(reference).scheme) and self._shared.resolves_canonical(
            self, reference, targets
        )

    @staticmethod
    def _matches_param(resource_type: str, resource: dict[str, Any], name: str, value: Any) -> bool:
        if name == "subject":
            if resource_type not in SUBJECT_SEARCH_TYPES:
                return True
            return _reference_matches(resource.get("subject"), value)
        if name == "patient":
            field = PATIENT_REFERENCE_FIELDS.get(resource_type)
            return field is not None and _reference_matches(resource.get(field), value)
        if name == "code":
            return _contains_code(resource, value)
        if name == "status":
            return bool(resource.get("status") == value)
        if name == "clinical-status":
            return resource_type == "Condition" and _contains_code(
                resource.get("clinicalStatus"), value
            )
        if name == "encounter":
            if resource_type == "DocumentReference":
                return _encounter_reference_matches(resource.get("context"), value)
            return _contains_encounter_reference(resource, value)
        if name == "date":
            date_values = value if isinstance(value, list) else [value]
            return bool(date_values) and all(
                _matches_date(resource_type, resource, item) for item in date_values
            )
        return False


@lru_cache(maxsize=_STORE_TEMPLATE_CACHE_SIZE)
def _validated_template(
    _bundle_hash: bytes, context: bytes | None, bundle: bytes, seed: int
) -> FHIRStore:
    return FHIRStore(
        json.loads(bundle),
        seed,
        shared_resources=json.loads(context) if context is not None else None,
    )


def _empty_filter(value: Any) -> bool:
    return value == "" or (isinstance(value, list) and not [item for item in value if item != ""])


def _reference_matches(value: Any, query: Any, resource_type: str = "Patient") -> bool:
    reference = value.get("reference") if isinstance(value, dict) else None
    if not isinstance(reference, str) or not isinstance(query, str):
        return False
    expected = query if "/" in query else f"{resource_type}/{query}"
    return reference == expected


def _contains_encounter_reference(value: Any, query: Any) -> bool:
    if isinstance(value, dict):
        return any(
            (
                _encounter_reference_matches(item, query)
                if key == "encounter"
                else _contains_encounter_reference(item, query)
            )
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_encounter_reference(item, query) for item in value)
    return False


def _encounter_reference_matches(value: Any, query: Any) -> bool:
    if isinstance(value, list):
        return any(_reference_matches(item, query, "Encounter") for item in value)
    return _reference_matches(value, query, "Encounter")


def _matches_date(resource_type: str, resource: dict[str, Any], query: Any) -> bool:
    if not isinstance(query, str):
        raise ValueError("date filters must be strings.")
    match = DATE_FILTER_PATTERN.fullmatch(query)
    if match is None:
        raise ValueError(
            f"invalid date filter {query!r}; expected [eq|ge|le|gt|lt]YYYY-MM-DD"
            " or a second-precision dateTime."
        )
    prefix = match.group(1) or "eq"
    query_date = date.fromisoformat(match.group(2))
    query_time = match.group(3)
    if query_time is None:
        lower = datetime.combine(query_date, time.min, tzinfo=UTC)
        upper = lower + timedelta(days=1)
    else:
        zone = match.group(4) or "Z"
        datetime_text = f"{match.group(2)}T{query_time}{zone.replace('Z', '+00:00')}"
        lower = datetime.fromisoformat(datetime_text).astimezone(UTC)
        upper = lower + timedelta(seconds=1)

    resource_date = _resource_date(resource_type, resource)
    if resource_date is None:
        return False
    actual = _parse_resource_datetime(resource_date)
    if actual is None:
        return False
    if prefix == "eq":
        return lower <= actual < upper
    if prefix == "ge":
        return actual >= lower
    if prefix == "le":
        return actual < upper
    if prefix == "gt":
        return actual >= upper
    return actual < lower


def _resource_date(resource_type: str, resource: dict[str, Any]) -> Any:
    for path in DATE_FIELDS.get(resource_type, ()):
        value: Any = resource
        for key in path:
            if not isinstance(value, dict):
                value = None
                break
            value = value.get(key)
        if value is not None:
            return value
    return None


def _parse_resource_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            parsed = datetime.combine(date.fromisoformat(value), time.min, tzinfo=UTC)
        else:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    except ValueError:
        return None


def _sort_by_date(
    resources: list[dict[str, Any]], resource_type: str, *, descending: bool
) -> list[dict[str, Any]]:
    dated: list[tuple[datetime, dict[str, Any]]] = []
    undated: list[dict[str, Any]] = []
    for resource in resources:
        parsed = _parse_resource_datetime(_resource_date(resource_type, resource))
        if parsed is None:
            undated.append(resource)
        else:
            dated.append((parsed, resource))
    dated.sort(key=lambda pair: pair[0], reverse=descending)
    undated.sort(key=lambda resource: str(resource.get("id", "")))
    return [resource for _, resource in dated] + undated


def _has_code(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("coding"), list)
        and any(
            isinstance(item, dict) and isinstance(item.get("code"), str) for item in value["coding"]
        )
    )


def _contains_code(value: Any, code: Any) -> bool:
    if not isinstance(code, str):
        return False
    if "|" in code:
        system, expected_code = code.split("|", 1)
        expected_system = system or None
    else:
        expected_code = code
        expected_system = None

    if isinstance(value, dict):
        codings = value.get("coding")
        if isinstance(codings, list) and any(
            isinstance(coding, dict)
            and coding.get("code") == expected_code
            and (expected_system is None or coding.get("system") == expected_system)
            for coding in codings
        ):
            return True
        return any(_contains_code(item, code) for item in value.values())
    if isinstance(value, list):
        return any(_contains_code(item, code) for item in value)
    return False
