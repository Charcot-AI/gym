"""Validate public post-DP retrospective exports."""

import json
from hashlib import sha256
from pathlib import Path

CONTRACTS = Path(__file__).parent / "contracts"
SCHEMA_PATH = CONTRACTS / "uncertainty_public_export.schema.json"


def export_sha256(document):
    """Hash the canonical JSON payload, including approval metadata."""
    payload = {key: value for key, value in document.items() if key != "export_sha256"}
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key in public export")
        result[key] = value
    return result


def load_export(path, *, approved_sha256):
    """Read only an export whose digest also matches the approval record."""
    source = path.read_text(encoding="utf-8")
    from jsonschema import Draft202012Validator  # noqa: PLC0415

    document = json.loads(source, object_pairs_hook=_unique_object)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    if not Draft202012Validator(schema).is_valid(document):
        raise ValueError("Invalid public retrospective export schema")
    digest = export_sha256(document)
    if document["export_sha256"] != digest:
        raise ValueError("Public export hash does not match its payload")
    if digest != approved_sha256:
        raise ValueError("Public export hash does not match the approval record")
    seen = set()
    for cell in document["cells"]:
        key = tuple(cell[field] for field in ("model", "target", "population", "metric"))
        if key in seen:
            raise ValueError("Duplicate public export cell")
        seen.add(key)
        interval = cell.get("ci95")
        if interval is not None and interval[0] > interval[1]:
            raise ValueError("Reversed public export confidence interval")
    return document
