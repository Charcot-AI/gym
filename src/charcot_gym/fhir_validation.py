"""Validate a resource against its FHIR R5 model."""

import re
from collections.abc import Callable, Iterator
from importlib import import_module
from typing import Annotated, Any, get_args, get_origin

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
            kind = issue["type"]
            path = resource_type
            for part in issue["loc"]:
                if part == "root" and kind != "extra_forbidden":
                    continue
                path += f"[{part}]" if isinstance(part, int) else f".{part}"
            is_structure = kind in {
                "extra_forbidden",
                "missing",
                "list_type",
                "too_short",
                "too_long",
            } or issue["msg"].startswith("Value error, Any of one field value is expected")
            message = "unknown element" if kind == "extra_forbidden" else issue["msg"]
            if kind != "extra_forbidden":
                message = _type_mismatch_message(model, resource, issue["loc"]) or message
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


def _type_mismatch_message(
    model: type[BaseModel], resource: dict[str, Any], location: tuple[Any, ...]
) -> str | None:
    current_model: type[BaseModel] | None = model
    current_value: Any = resource
    annotation: Any = None
    for part in location:
        if part == "root":
            continue
        if isinstance(part, int):
            if not isinstance(current_value, list) or part >= len(current_value):
                return None
            current_value = current_value[part]
            annotation = _list_item_type(annotation)
            current_model = _model_type(annotation)
            continue
        if current_model is None:
            return None
        field_item = next(
            (
                (name, field)
                for name, field in current_model.model_fields.items()
                if part in (name, field.alias)
            ),
            None,
        )
        if field_item is None:
            return None
        name, field = field_item
        key = field.alias or name
        if not isinstance(current_value, dict) or key not in current_value:
            return None
        annotation = field.annotation
        current_value = current_value[key]
        current_model = _model_type(annotation)
    expected = _expected_complex_type(annotation)
    if expected is None:
        return None
    expected_type, expected_shape = expected
    actual_type = _json_type(current_value)
    if actual_type == expected_shape:
        return None
    return f"expected {expected_type}, got {actual_type}"


def _expected_complex_type(annotation: Any) -> tuple[str, str] | None:
    annotation = _unwrap_type(annotation)
    if get_origin(annotation) is list:
        item_type = _model_type(_list_item_type(annotation))
        if item_type is not None:
            return f"array of {_model_type_name(item_type)}", "array"
        return None
    model = _model_type(annotation)
    if model is not None:
        return f"{_model_type_name(model)} object", "object"
    return None


def _model_type(annotation: Any) -> type[BaseModel] | None:
    annotation = _unwrap_type(annotation)
    if get_origin(annotation) is list:
        return _model_type(_list_item_type(annotation))
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    model_path = getattr(annotation, "_model_klass", None)
    if isinstance(model_path, str):
        module_path, _, class_name = model_path.rpartition(".")
        if module_path:
            model = getattr(import_module(module_path), class_name, None)
            if isinstance(model, type) and issubclass(model, BaseModel):
                return model
    return None


def _list_item_type(annotation: Any) -> Any:
    annotation = _unwrap_type(annotation)
    args = get_args(annotation)
    return args[0] if get_origin(annotation) is list and args else None


def _unwrap_type(annotation: Any) -> Any:
    while True:
        if get_origin(annotation) is Annotated:
            annotation = get_args(annotation)[0]
            continue
        args = get_args(annotation)
        if type(None) in args:
            non_none = [arg for arg in args if arg is not type(None)]
            if len(non_none) == 1:
                annotation = non_none[0]
                continue
        return annotation


def _model_type_name(model: type[BaseModel]) -> str:
    name = model.__name__
    return name.removesuffix("Type")


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    return type(value).__name__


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
            return [
                _issue(
                    path,
                    "invalid",
                    f"expected {_model_type_name(type(parsed))} object, got {_json_type(value)}",
                )
            ]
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
