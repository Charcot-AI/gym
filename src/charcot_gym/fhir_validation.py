"""Validate a resource against its FHIR R5 model."""

import re
from collections.abc import Callable, Iterator
from typing import Any, get_args

from fhir.resources import get_fhir_model_class
from fhir.resources.codeablereference import CodeableReference
from fhir.resources.reference import Reference
from fhir.resources.resource import Resource
from fhir_core.types import Canonical
from pydantic import BaseModel, ValidationError

REFERENCE_PATTERN = re.compile(r"^([A-Z][A-Za-z]+)/([A-Za-z0-9.-]{1,64})$")
ReferenceCheck = Callable[[str, tuple[str, ...], bool], None]


class FHIRValidationError(ValueError):
    """A rejected write and its FHIR OperationOutcome."""

    def __init__(self, issues: list[dict[str, Any]]) -> None:
        self.outcome = {"resourceType": "OperationOutcome", "issue": issues}
        super().__init__("OperationOutcome: " + "; ".join(issue["diagnostics"] for issue in issues))


def require_valid_resource(
    resource: dict[str, Any], *, check_reference: ReferenceCheck | None = None
) -> None:
    """Reject a resource that does not match its R5 structure."""
    if issues := validate_resource(resource, check_reference=check_reference):
        raise FHIRValidationError(issues)


def validate_resource(
    resource: dict[str, Any], *, check_reference: ReferenceCheck | None = None
) -> list[dict[str, Any]]:
    """Return structural validation issues without changing the resource."""
    resource_type = resource.get("resourceType")
    if not isinstance(resource_type, str):
        return [_issue("resourceType", "structure", "expected a FHIR resource type")]
    try:
        model = get_fhir_model_class(resource_type)
    except ValueError:
        return [_issue("resourceType", "structure", f"unknown resource type {resource_type!r}")]
    if not issubclass(model, Resource):
        return [_issue("resourceType", "structure", f"unknown resource type {resource_type!r}")]
    try:
        parsed = model.model_validate(resource)
    except KeyError as error:
        if issues := _unknown_nested_resource_issues(resource, resource_type, error.args[0]):
            return issues
        raise
    except ValidationError as error:
        issues = []
        for issue in error.errors(include_url=False, include_context=False, include_input=False):
            path = resource_type
            for part in issue["loc"]:
                path += f"[{part}]" if isinstance(part, int) else f".{part}"
            kind = issue["type"]
            is_structure = kind in {
                "extra_forbidden",
                "missing",
                "list_type",
                "too_short",
                "too_long",
            } or issue["msg"].startswith("Value error, Any of one field value is expected")
            message = "unknown element" if kind == "extra_forbidden" else issue["msg"]
            issues.append(_issue(path, "structure" if is_structure else "invalid", message))
        return issues
    issues = _encoded_complex_issues(resource, parsed, resource_type)
    if not issues:
        references = list(_references(parsed, resource_type))
        for reference, targets, canonical, path in references:
            if (
                not canonical
                and targets
                and "Resource" not in targets
                and (match := REFERENCE_PATTERN.fullmatch(reference))
                and match[1] not in targets
            ):
                issues.append(_issue(path, "invalid", "reference target type is not allowed"))
        if not issues and check_reference is not None:
            for reference, targets, canonical, _ in references:
                check_reference(reference, targets, canonical)
    return issues


def _is_canonical(annotation: Any) -> bool:
    return isinstance(annotation, Canonical) or any(
        _is_canonical(arg) for arg in get_args(annotation)
    )


def _references(
    value: Any, path: str, targets: tuple[str, ...] = ()
) -> Iterator[tuple[str, tuple[str, ...], bool, str]]:
    if isinstance(value, Reference) and isinstance(value.reference, str):
        yield value.reference, targets, False, f"{path}.reference"
    if isinstance(value, BaseModel):
        for name in value.model_fields_set:
            field = type(value).model_fields[name]
            child = getattr(value, name)
            if child is None:
                continue
            extra = field.json_schema_extra
            hints = extra.get("enum_reference_types") if isinstance(extra, dict) else None
            field_targets = (
                tuple(hint for hint in hints if isinstance(hint, str))
                if isinstance(hints, list)
                else ()
            )
            if isinstance(value, CodeableReference) and name == "reference":
                field_targets = field_targets or targets
            child_path = f"{path}.{field.alias or name}"
            if _is_canonical(field.annotation) or any(
                isinstance(item, Canonical) for item in field.metadata
            ):
                # Profile declarations describe the resource rather than link to stored data.
                if field_targets == ("StructureDefinition",):
                    continue
                for reference in child if isinstance(child, list) else [child]:
                    if isinstance(reference, str):
                        yield reference, field_targets, True, child_path
            else:
                yield from _references(child, child_path, field_targets)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _references(child, f"{path}[{index}]", targets)


def _unknown_nested_resource_issues(value: Any, path: str, model_key: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        resource_type = value.get("resourceType")
        if isinstance(resource_type, str) and model_key == f"{resource_type}Type":
            return [
                _issue(
                    f"{path}.resourceType", "structure", f"unknown resource type {resource_type!r}"
                )
            ]
        return [
            issue
            for key, child in value.items()
            for issue in _unknown_nested_resource_issues(child, f"{path}.{key}", model_key)
        ]
    if isinstance(value, list):
        return [
            issue
            for index, child in enumerate(value)
            for issue in _unknown_nested_resource_issues(child, f"{path}[{index}]", model_key)
        ]
    return []


def _encoded_complex_issues(value: Any, parsed: Any, path: str) -> list[dict[str, Any]]:
    if isinstance(parsed, BaseModel):
        if isinstance(value, (str, bytes)):
            return [_issue(path, "invalid", "expected a FHIR object, not encoded JSON")]
        if isinstance(value, dict):
            issues = []
            for name, field in type(parsed).model_fields.items():
                key = field.alias or name
                if key in value:
                    issues.extend(
                        _encoded_complex_issues(value[key], getattr(parsed, name), f"{path}.{key}")
                    )
            return issues
    elif isinstance(value, list) and isinstance(parsed, list):
        return [
            issue
            for index, (item, parsed_item) in enumerate(zip(value, parsed, strict=False))
            for issue in _encoded_complex_issues(item, parsed_item, f"{path}[{index}]")
        ]
    return []


def _issue(path: str, code: str, message: str) -> dict[str, Any]:
    return {
        "severity": "error",
        "code": code,
        "diagnostics": f"{path}: {message}",
        "expression": [path],
    }
