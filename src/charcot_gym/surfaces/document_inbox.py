"""Render scoped actor evidence as an inbox attachment."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from charcot_gym.domain.actors import ActorContext, ActorEvent, respond
from charcot_gym.domain.policies import FhirResource
from charcot_gym.surfaces.tool_spec import (
    ToolSpec,
    context_only,
    environment_data,
)


@dataclass(frozen=True)
class InboxDocument:
    """A rendered inbox entry with a structured clinical attachment."""

    title: str
    text: str
    attachment: FhirResource


def clinical_evidence(
    context: ActorContext, *, clock: datetime, seed: int
) -> InboxDocument | FhirResource:
    """Ask the scoped clinician for the currently available evidence."""
    evidence = respond(
        ActorEvent(kind="collect-evidence"), context, clock=clock, seed=seed
    ).resource
    if evidence["resourceType"] == "OperationOutcome":
        return evidence
    quantity = evidence["item"][0]["answer"][0]["valueQuantity"]
    unit = quantity.get("unit") or quantity.get("code")
    measurement = f"{quantity['value']} {unit}" if unit else str(quantity["value"])
    return InboxDocument(
        title="Completed clinical questionnaire",
        text=f"Recorded measurement: {measurement}",
        attachment=evidence,
    )


def _inbox_list(environment: Mapping[str, Any], arguments: Mapping[str, Any]) -> Any:
    inbox = environment_data(environment, "inbox")
    documents = inbox.get("documents", [])
    patient_id = arguments.get("patient_id")
    items = [
        {key: document[key] for key in ("document_id", "received_at", "source", "title")}
        for document in documents
        if isinstance(document, Mapping)
        and (patient_id is None or document.get("patient_id") == patient_id)
    ]
    if "page_size" not in inbox:
        return items
    size = inbox["page_size"]
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError("inbox page_size must be a positive integer")
    cursor = arguments.get("cursor", "0")
    if not isinstance(cursor, str) or not cursor.isdecimal():
        raise ValueError("invalid inbox cursor")
    offset = int(cursor)
    if offset > len(items) or offset % size:
        raise ValueError("invalid inbox cursor")
    end = offset + size
    return {"items": items[offset:end], "next_cursor": str(end) if end < len(items) else None}


def _inbox_get(environment: Mapping[str, Any], arguments: Mapping[str, Any]) -> Any:
    inbox = environment_data(environment, "inbox")
    document_id = arguments["document_id"]
    for document in inbox.get("documents", []):
        if isinstance(document, Mapping) and document.get("document_id") == document_id:
            if "attachments" in document:
                return {
                    "document_id": document_id,
                    "content": document.get("content", ""),
                    "attachments": [
                        {key: item[key] for key in ("attachment_id", "title", "content_type")}
                        for item in document["attachments"]
                    ],
                }
            if "pages" in document:
                return {"document_id": document_id, "pages": document["pages"]}
            return document.get("content", "")
    raise ValueError(f"document not found: {document_id}")


def _inbox_attachment_get(environment: Mapping[str, Any], arguments: Mapping[str, Any]) -> Any:
    inbox = environment_data(environment, "inbox")
    for document in inbox.get("documents", []):
        if document.get("document_id") == arguments["document_id"]:
            for attachment in document.get("attachments", []):
                if attachment.get("attachment_id") == arguments["attachment_id"]:
                    return attachment["content"]
    raise ValueError("attachment not found")


TOOLS = (
    ToolSpec(
        name="inbox_list",
        description="List read-only incoming documents for a patient. When pagination is "
        "configured, "
        "returns items and next_cursor; pass next_cursor as cursor to fetch the next page.",
        parameters={
            "type": "object",
            "properties": {
                "patient_id": {"type": "string"},
                "cursor": {"type": "string"},
            },
            "additionalProperties": False,
        },
        handler=context_only,
        environment_handler=_inbox_list,
    ),
    ToolSpec(
        name="inbox_get",
        description="Retrieve a read-only incoming document by document_id. Attachment manifests "
        "omit "
        "contents; use inbox_attachment_get to read each attachment.",
        parameters={
            "type": "object",
            "properties": {"document_id": {"type": "string"}},
            "required": ["document_id"],
            "additionalProperties": False,
        },
        handler=context_only,
        environment_handler=_inbox_get,
    ),
    ToolSpec(
        name="inbox_attachment_get",
        description="Read an incoming document attachment by document_id and attachment_id.",
        parameters={
            "type": "object",
            "properties": {
                "document_id": {"type": "string"},
                "attachment_id": {"type": "string"},
            },
            "required": ["document_id", "attachment_id"],
            "additionalProperties": False,
        },
        handler=context_only,
        environment_handler=_inbox_attachment_get,
    ),
)
