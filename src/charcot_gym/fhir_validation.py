"""Validate a resource against its FHIR R5 model."""

from typing import Any

from fhir.resources import get_fhir_model_class
from fhir.resources.resource import Resource
from pydantic import BaseModel, ValidationError


class FHIRValidationError(ValueError):
    """A rejected write and its FHIR OperationOutcome."""

    def __init__(self, issues: list[dict[str, Any]]) -> None:
        self.outcome = {"resourceType": "OperationOutcome", "issue": issues}
        super().__init__("OperationOutcome: " + "; ".join(issue["diagnostics"] for issue in issues))


def require_valid_resource(resource: dict[str, Any]) -> None:
    """Reject a resource that does not match its R5 structure."""
    if issues := validate_resource(resource):
        raise FHIRValidationError(issues)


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
    return _encoded_complex_issues(resource, parsed, resource_type)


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
