"""Restrict in-memory FHIR operations to a patient and resource capabilities."""

from collections.abc import Iterator
from typing import Any

from charcot_gym.domain.policies import FhirResource, outcome
from charcot_gym.fhir_store import PATIENT_REFERENCE_FIELDS, FHIRStore
from charcot_gym.fhir_validation import FHIRValidationError


def _references(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        if isinstance(reference := value.get("reference"), str):
            yield reference
        for child in value.values():
            yield from _references(child)
    elif isinstance(value, list):
        for child in value:
            yield from _references(child)


class PatientStore:
    """A patient-scoped store port returning resources or OperationOutcome."""

    def __init__(
        self, store: FHIRStore, *, subject: str, readable: frozenset[str], writable: frozenset[str]
    ) -> None:
        if writable - readable or (readable - {"Patient"} - PATIENT_REFERENCE_FIELDS.keys()):
            raise ValueError("Store capabilities must name supported patient-scoped resource types")
        self._store = store
        self._subject = subject
        self._readable = readable
        self._writable = writable

    @property
    def subject(self) -> str:
        """Return the trusted subject reference for this store view."""
        return self._subject

    def _owns(self, resource: FhirResource) -> bool:
        kind = resource.get("resourceType")
        if kind == "Patient":
            return f"Patient/{resource.get('id')}" == self._subject
        field = PATIENT_REFERENCE_FIELDS.get(kind) if isinstance(kind, str) else None
        return field is not None and resource.get(field, {}).get("reference") == self._subject

    def search(self, resource_type: str, params: dict[str, Any] | None = None) -> FhirResource:
        """Return a FHIR searchset Bundle limited to the authorized patient."""
        if resource_type not in self._readable:
            return outcome("forbidden", "Resource type is outside the permitted scope")
        filters = dict(params or {})
        count = filters.pop("_count", None)
        if count not in (None, "") and (type(count) is not int or count < 0):
            return outcome("invalid", "Expected a non-negative integer count")
        try:
            resources = [
                item for item in self._store.search(resource_type, filters) if self._owns(item)
            ]
        except (TypeError, ValueError):
            return outcome("invalid", "Unsupported search parameters")
        return {
            "resourceType": "Bundle",
            "type": "searchset",
            "total": len(resources),
            "entry": [
                {"resource": item} for item in resources[: count if type(count) is int else None]
            ],
        }

    def read(self, resource_type: str, resource_id: str) -> FhirResource:
        """Return a detached resource without revealing out-of-scope existence."""
        if resource_type in self._readable:
            try:
                resource = self._store.read(resource_type, resource_id)
                if self._owns(resource):
                    return resource
            except ValueError:
                pass
        return outcome("not-found", "Resource is not available")

    def create(self, resource: FhirResource) -> FhirResource:
        """Create a resource after ownership and R5 validation."""
        return self._write(resource)

    def update(self, resource_type: str, resource_id: str, resource: FhirResource) -> FhirResource:
        """Update a resource without changing its scope."""
        if self.read(resource_type, resource_id)["resourceType"] == "OperationOutcome":
            return outcome("not-found", "Resource is not available")
        if resource.get("resourceType") != resource_type:
            return outcome("invalid", "Resource type does not match the target")
        return self._write(resource, (resource_type, resource_id))

    def _write(self, resource: FhirResource, target: tuple[str, str] | None = None) -> FhirResource:
        try:
            kind = resource.get("resourceType")
            if not isinstance(kind, str) or kind not in self._writable:
                return outcome("forbidden", "Writes to this resource type are not permitted")
            if not self._owns(resource) or any(
                reference != self._subject
                and self.read(*reference.split("/", 1))["resourceType"] == "OperationOutcome"
                for reference in _references(resource)
                if "/" in reference
            ):
                return outcome("forbidden", "Write is outside the authorized patient scope")
            if target is None:
                return self._store.create(resource)
            return self._store.update(*target, resource)
        except FHIRValidationError as error:
            return error.outcome
        except (AttributeError, TypeError, ValueError):
            return outcome("invalid", "Resource does not match the store contract")
