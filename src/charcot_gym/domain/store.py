"""Restrict in-memory FHIR operations to a patient and resource capabilities."""

from collections.abc import Iterable
from typing import Any
from urllib.parse import urlsplit

from charcot_gym.domain.policies import FhirResource, outcome
from charcot_gym.fhir_store import (
    CANONICAL_REFERENCE_TYPES,
    PATIENT_REFERENCE_FIELDS,
    REFERENCE_PATTERN,
    SHARED_REFERENCE_TYPES,
    FHIRStore,
)
from charcot_gym.fhir_validation import FHIRValidationError


class _ReferenceScopeError(ValueError):
    pass


class PatientStore:
    """A patient-scoped store port returning resources or OperationOutcome."""

    def __init__(
        self,
        store: FHIRStore,
        *,
        subject: str,
        readable: frozenset[str],
        writable: frozenset[str],
        shared_resources: Iterable[FhirResource] = (),
    ) -> None:
        if writable - readable or (readable - {"Patient"} - PATIENT_REFERENCE_FIELDS.keys()):
            raise ValueError("Store capabilities must name supported patient-scoped resource types")
        self._store = store
        self._subject = subject
        self._readable = readable
        self._writable = writable
        self._shared_ids: set[tuple[str, str]] = set()
        self._canonical_urls: set[tuple[str, str]] = set()
        for resource in shared_resources:
            kind, resource_id = resource.get("resourceType"), resource.get("id")
            if not isinstance(kind, str):
                continue
            if kind in SHARED_REFERENCE_TYPES | CANONICAL_REFERENCE_TYPES and isinstance(
                resource_id, str
            ):
                self._shared_ids.add((kind, resource_id))
            if kind in CANONICAL_REFERENCE_TYPES and isinstance(url := resource.get("url"), str):
                self._canonical_urls.add((kind, url))
                if isinstance(version := resource.get("version"), str):
                    self._canonical_urls.add((kind, f"{url}|{version}"))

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
            if not self._owns(resource):
                return outcome("forbidden", "Write is outside the authorized patient scope")
            if target is None:
                return self._store.create(resource, check_reference=self._check_reference)
            return self._store.update(*target, resource, check_reference=self._check_reference)
        except _ReferenceScopeError:
            return outcome("forbidden", "Reference is outside the authorized resource scope")
        except FHIRValidationError as error:
            return error.outcome
        except (AttributeError, TypeError, ValueError):
            return outcome("invalid", "Resource does not match the store contract")

    def _check_reference(self, reference: str, canonical_targets: tuple[str, ...] | None) -> None:
        targets = CANONICAL_REFERENCE_TYPES
        if canonical_targets:
            targets = targets.intersection(canonical_targets)
        if match := REFERENCE_PATTERN.fullmatch(reference):
            kind, resource_id = match.groups()
            shared = SHARED_REFERENCE_TYPES if canonical_targets is None else targets
            if kind in shared:
                if (kind, resource_id) in self._shared_ids:
                    return
                try:
                    self._store.read(kind, resource_id)
                except ValueError:
                    pass
                else:
                    return
            elif canonical_targets is None:
                if reference == self._subject:
                    self._store.read(kind, resource_id)
                    return
                if self.read(kind, resource_id)["resourceType"] != "OperationOutcome":
                    return
        elif urlsplit(reference).scheme and self._resolves_canonical(reference, targets):
            return
        raise _ReferenceScopeError

    def _resolves_canonical(self, reference: str, targets: frozenset[str]) -> bool:
        url, has_version, version = reference.partition("|")
        return any(
            (kind, reference) in self._canonical_urls
            or any(
                resource.get("url") == url
                and (not has_version or resource.get("version") == version)
                for resource in self._store.search(kind)
            )
            for kind in targets
        )
