"""Validate a resource against its FHIR R5 model."""

from typing import Any

from fhir.resources import get_fhir_model_class
from fhir.resources.resource import Resource
from pydantic import ValidationError


def validate_resource(resource: dict[str, Any]) -> list[dict[str, Any]]:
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
        model.model_validate(resource)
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
            }
            message = "unknown element" if kind == "extra_forbidden" else issue["msg"]
            issues.append(_issue(path, "structure" if is_structure else "invalid", message))
        return issues
    return []


def _issue(path: str, code: str, message: str) -> dict[str, Any]:
    return {
        "severity": "error",
        "code": code,
        "diagnostics": f"{path}: {message}",
        "expression": [path],
    }
