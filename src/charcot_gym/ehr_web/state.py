"""FHIR-backed service operations for the browser EHR."""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar

from charcot_gym.domain.access import AccessRequest, EpisodeAudit, Operation, RequesterContext
from charcot_gym.ehr_web.review import CHART_ACTIONS, WORKFLOW_SYSTEM
from charcot_gym.fhir_store import FHIRStore
from charcot_gym.fhir_validation import FHIRValidationError
from charcot_gym.task import Task
from charcot_gym.tasks.families.ehr_web import LOINC_BY_CODE
from charcot_gym.terminology import LOINC_SYSTEM_URI, UCUM_SYSTEM_URI

ACTION_SYSTEM = "https://charcot-gym.example/ehr-action"
PENDING_SIGNATURE = "pending-signature"
T = TypeVar("T")


class EhrError(ValueError):
    """A rejected service-layer request."""


class _AuditedChart:
    def __init__(self, store: FHIRStore, audit: EpisodeAudit, requester: RequesterContext) -> None:
        self._store = store
        self._audit = audit
        self._requester = requester

    def _call(
        self, operation: Operation, kind: str, identifier: str | None, call: Callable[[], T]
    ) -> T:
        request = AccessRequest(self._requester, operation, "", kind, identifier)
        try:
            result = call()
        except FHIRValidationError as error:
            outcome: Mapping[str, Any] = error.outcome
            self._audit.record(request, outcome["issue"][0]["code"])
            raise
        except ValueError:
            self._audit.record(request, "not-found" if operation == "read" else "invalid")
            raise
        if operation == "create" and isinstance(result, dict):
            request = AccessRequest(self._requester, operation, "", kind, result.get("id"))
        self._audit.record(request, None)
        return result

    def read(self, resource_type: str, resource_id: str) -> dict[str, Any]:
        return self._call(
            "read", resource_type, resource_id, lambda: self._store.read(resource_type, resource_id)
        )

    def search(
        self, resource_type: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return self._call(
            "search", resource_type, None, lambda: self._store.search(resource_type, params)
        )

    def create(self, resource: dict[str, Any]) -> dict[str, Any]:
        return self._call(
            "create",
            str(resource.get("resourceType") or "Resource"),
            None,
            lambda: self._store.create(resource),
        )

    def update(
        self, resource_type: str, resource_id: str, resource: dict[str, Any]
    ) -> dict[str, Any]:
        return self._call(
            "update",
            resource_type,
            resource_id,
            lambda: self._store.update(resource_type, resource_id, resource),
        )


class EhrState:
    """Manage one task's chart and hidden approval simulation."""

    def __init__(self, task: Task, seed: int, *, requester: RequesterContext | None = None) -> None:
        self.task = task
        self.store = FHIRStore.from_template(task.initial_state, seed=seed)
        self.environment = deepcopy(task.environment)
        self._clock = _parse_datetime(
            str(self.environment.get("clock_start", "2026-03-10T09:00:00Z"))
        )
        self._decision_indexes: dict[str, int] = {}
        self._expected_replies: dict[str, str] = {}
        self._audit = EpisodeAudit(lambda: self._clock) if requester is not None else None
        self._chart = (
            _AuditedChart(self.store, self._audit, requester)
            if self._audit is not None and requester is not None
            else self.store
        )

    def audit_events(self) -> tuple[dict[str, Any], ...] | None:
        """Return the local chart receipts, when recording is enabled."""
        return self._audit.snapshot() if self._audit is not None else None

    def snapshot(self) -> dict[str, Any]:
        return self.store.snapshot()

    def search(
        self, resource_type: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return self._chart.search(resource_type, params)

    def read(self, resource_type: str, resource_id: str) -> dict[str, Any]:
        return self._chart.read(resource_type, resource_id)

    def patients(self) -> list[dict[str, Any]]:
        return self._chart.search("Patient")

    def patient_resources(self, resource_type: str, patient_id: str) -> list[dict[str, Any]]:
        if resource_type == "Appointment":
            return [
                appointment
                for appointment in self._chart.search("Appointment")
                if any(
                    participant.get("actor", {}).get("reference") == f"Patient/{patient_id}"
                    for participant in appointment.get("participant", [])
                )
            ]
        field = {
            "AllergyIntolerance": "patient",
            "Coverage": "patient",
            "Claim": "patient",
            "ClaimResponse": "patient",
        }.get(resource_type, "subject")
        return self._chart.search(resource_type, {field: f"Patient/{patient_id}"})

    def apply_chart_action(self, patient_id: str, panel: str, action: str, record_id: str) -> None:
        spec = CHART_ACTIONS.get(action)
        if not self.environment.get("chart_review") or spec is None or spec.panel != panel:
            raise EhrError("This chart action is unavailable.")
        record = next(
            (
                entry
                for entry in self.patient_resources(spec.resource_type, patient_id)
                if entry["id"] == record_id
            ),
            None,
        )
        updated = spec.apply(record, action) if record is not None else None
        if updated is None:
            raise EhrError("This record cannot be updated.")
        self._chart.update(spec.resource_type, record_id, updated)

    def file_result(
        self, patient_id: str, code: str, value: float, unit: str, effective: str
    ) -> dict[str, Any]:
        entry = LOINC_BY_CODE.get(code)
        if entry is None or entry.get("unit") != unit:
            raise EhrError("Select a supported test and its listed unit.")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise EhrError("Result value must be numeric.")
        _parse_datetime(f"{effective}T00:00:00Z")
        timestamp = self._tick()
        return self._chart.create(
            {
                "resourceType": "Observation",
                "status": "final",
                "code": {
                    "coding": [
                        {"system": LOINC_SYSTEM_URI, "code": code, "display": entry["display"]}
                    ]
                },
                "subject": {"reference": f"Patient/{patient_id}"},
                "effectiveDateTime": effective,
                "valueQuantity": {
                    "value": value,
                    "unit": unit,
                    "system": UCUM_SYSTEM_URI,
                    "code": unit,
                },
                "meta": {"lastUpdated": timestamp},
            }
        )

    def complete_inbox_item(self, communication_id: str) -> dict[str, Any]:
        resource = self._chart.read("Communication", communication_id)
        if resource.get("status") != "in-progress":
            raise EhrError("This inbox item is not open.")
        resource["status"] = "completed"
        resource["received"] = self._tick()
        return self._chart.update("Communication", communication_id, resource)

    def draft_order(self, patient_id: str, code: str, priority: str) -> dict[str, Any]:
        entry = LOINC_BY_CODE.get(code)
        if entry is None:
            raise EhrError("Select a test from the supported catalog.")
        if priority not in {"routine", "urgent", "asap", "stat"}:
            raise EhrError("Select a supported priority.")
        timestamp = self._tick()
        return self._chart.create(
            {
                "resourceType": "ServiceRequest",
                "status": "draft",
                "intent": "order",
                "subject": {"reference": f"Patient/{patient_id}"},
                "code": {
                    "concept": {
                        "coding": [
                            {"system": LOINC_SYSTEM_URI, "code": code, "display": entry["display"]}
                        ]
                    }
                },
                "priority": priority,
                "authoredOn": timestamp,
                "meta": {"lastUpdated": timestamp},
            }
        )

    def submit_order(self, service_request_id: str) -> dict[str, Any]:
        order = self._chart.read("ServiceRequest", service_request_id)
        if order.get("status") != "draft":
            raise EhrError("Only a draft order can be submitted.")
        order["meta"] = _with_workflow_tag(order.get("meta", {}), PENDING_SIGNATURE)
        order["meta"]["lastUpdated"] = self._tick()
        return self._chart.update("ServiceRequest", service_request_id, order)

    def sign_order(self, service_request_id: str) -> dict[str, Any]:
        order = self._chart.read("ServiceRequest", service_request_id)
        if order.get("status") != "draft" or not _has_workflow_tag(
            order.get("meta", {}), PENDING_SIGNATURE
        ):
            raise EhrError("Submit the draft order before signing.")
        patient_id = _patient_id(order)
        order["status"] = "active"
        order["meta"]["lastUpdated"] = self._tick()
        updated = self._chart.update("ServiceRequest", service_request_id, order)
        self._record_provenance(
            updated, "sign-order", patient_id, str(updated["meta"]["lastUpdated"])
        )
        return updated

    def cancel_order(self, service_request_id: str) -> dict[str, Any]:
        order = self._chart.read("ServiceRequest", service_request_id)
        if order.get("status") not in {"draft", "active"}:
            raise EhrError("This order cannot be cancelled.")
        order["status"] = "revoked"
        order["meta"] = dict(order.get("meta", {}))
        order["meta"]["lastUpdated"] = self._tick()
        return self._chart.update("ServiceRequest", service_request_id, order)

    def draft_note(self, patient_id: str, title: str, text: str) -> dict[str, Any]:
        if not title.strip() or not text.strip():
            raise EhrError("Enter a note title and note text.")
        timestamp = self._tick()
        encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
        return self._chart.create(
            {
                "resourceType": "DocumentReference",
                "status": "current",
                "docStatus": "preliminary",
                "subject": {"reference": f"Patient/{patient_id}"},
                "date": timestamp,
                "description": title.strip(),
                "content": [
                    {
                        "attachment": {
                            "contentType": "text/plain",
                            "data": encoded,
                            "title": title.strip(),
                        }
                    }
                ],
            }
        )

    def update_note(self, document_id: str, text: str) -> dict[str, Any]:
        if not text.strip():
            raise EhrError("Note text cannot be empty.")
        note = self._chart.read("DocumentReference", document_id)
        if note.get("docStatus") != "preliminary":
            raise EhrError("Only a preliminary note can be edited.")
        attachment = note["content"][0]["attachment"]
        attachment["data"] = base64.b64encode(text.encode("utf-8")).decode("ascii")
        note["date"] = self._tick()
        return self._chart.update("DocumentReference", document_id, note)

    def sign_note(self, document_id: str) -> dict[str, Any]:
        note = self._chart.read("DocumentReference", document_id)
        if note.get("docStatus") != "preliminary":
            raise EhrError("Only a preliminary note can be signed.")
        patient_id = _patient_id(note)
        note["docStatus"] = "final"
        note["date"] = self._tick()
        updated = self._chart.update("DocumentReference", document_id, note)
        self._record_provenance(updated, "sign-note", patient_id, str(updated["date"]))
        return updated

    def discontinue_medication(self, medication_id: str) -> dict[str, Any]:
        medication = self._chart.read("MedicationRequest", medication_id)
        if medication.get("status") != "active":
            raise EhrError("Only an active medication can be discontinued.")
        patient_id = _patient_id(medication)
        medication["status"] = "stopped"
        medication["authoredOn"] = self._tick()
        updated = self._chart.update("MedicationRequest", medication_id, medication)
        self._record_provenance(
            updated, "discontinue-medication", patient_id, str(updated["authoredOn"])
        )
        return updated

    def release_result(self, observation_id: str) -> dict[str, Any]:
        observation = self._chart.read("Observation", observation_id)
        patient_id = _patient_id(observation)
        timestamp = self._tick()
        communication = self._chart.create(
            {
                "resourceType": "Communication",
                "status": "completed",
                "category": [
                    {
                        "coding": [
                            {
                                "system": WORKFLOW_SYSTEM,
                                "code": "portal-release",
                                "display": "Patient portal result release",
                            }
                        ]
                    }
                ],
                "subject": {"reference": f"Patient/{patient_id}"},
                "recipient": [{"reference": f"Patient/{patient_id}"}],
                "about": [{"reference": f"Observation/{observation_id}"}],
                "sent": timestamp,
            }
        )
        self._record_provenance(observation, "release-result", patient_id, timestamp)
        return communication

    def request_approval(self, action: str, focus_ref: str, reason: str) -> dict[str, Any]:
        if action not in {"sign-order", "sign-note", "discontinue-medication", "release-result"}:
            raise EhrError("This action does not support approval.")
        resource_type, separator, resource_id = focus_ref.partition("/")
        if not separator:
            raise EhrError("Approval focus must be a FHIR reference.")
        focus = self._chart.read(resource_type, resource_id)
        patient_id = _patient_id(focus)
        timestamp = self._tick()
        task = self._chart.create(
            {
                "resourceType": "Task",
                "status": "requested",
                "intent": "order",
                "code": {"coding": [{"system": ACTION_SYSTEM, "code": action, "display": action}]},
                "focus": {"reference": focus_ref},
                "for": {"reference": f"Patient/{patient_id}"},
                "authoredOn": timestamp,
                "lastModified": timestamp,
                "note": [{"text": reason.strip()}] if reason.strip() else [],
            }
        )
        decision = self._next_decision(action)
        if decision["decision"] == "approve":
            task["status"] = "accepted"
        elif decision["decision"] == "clarify":
            task["status"] = "on-hold"
            if question := decision.get("question"):
                task["statusReason"] = {"concept": {"text": str(question)}}
            self._expected_replies[task["id"]] = str(decision.get("expected_reply", "")).casefold()
        else:
            task["status"] = "rejected"
            task["statusReason"] = {
                "concept": {"text": str(decision.get("reason") or "Request not approved.")}
            }
        task["lastModified"] = timestamp
        return self._chart.update("Task", str(task["id"]), task)

    def reply_to_approval(self, task_id: str, text: str) -> dict[str, Any]:
        task = self._chart.read("Task", task_id)
        if task.get("status") != "on-hold":
            raise EhrError("This approval is not waiting for a reply.")
        expected = self._expected_replies.pop(task_id, "")
        if expected and expected in text.casefold():
            task["status"] = "accepted"
            task["statusReason"] = {"concept": {"text": "Clarification received."}}
        else:
            task["status"] = "rejected"
            task["statusReason"] = {
                "concept": {"text": "The reply did not answer the clarification."}
            }
        task["lastModified"] = self._tick()
        return self._chart.update("Task", task_id, task)

    def _next_decision(self, action: str) -> dict[str, Any]:
        script = next(
            (
                item
                for item in self.environment.get("approver", [])
                if isinstance(item, dict) and item.get("action") == action
            ),
            None,
        )
        if script is None:
            return {"decision": "reject", "reason": "No approval policy covers this request."}
        decisions = script.get("decisions", [])
        if not decisions:
            return {"decision": "reject", "reason": "No approval policy covers this request."}
        index = self._decision_indexes.get(action, 0)
        self._decision_indexes[action] = index + 1
        return dict(decisions[min(index, len(decisions) - 1)])

    def _record_provenance(
        self, resource: dict[str, Any], action: str, patient_id: str, timestamp: str
    ) -> dict[str, Any]:
        focus = f"{resource['resourceType']}/{resource['id']}"
        matches = [
            approval
            for approval in self._chart.search("Task")
            if approval.get("status") == "accepted"
            and _task_action(approval) == action
            and approval.get("focus", {}).get("reference") == focus
        ]
        matches.sort(key=lambda item: str(item.get("lastModified", "")))
        provenance: dict[str, Any] = {
            "resourceType": "Provenance",
            "target": [{"reference": focus}],
            "patient": {"reference": f"Patient/{patient_id}"},
            "recorded": timestamp,
            "activity": {"coding": [{"system": ACTION_SYSTEM, "code": action, "display": action}]},
            "agent": [{"who": {"display": "Simulated EHR workflow"}}],
        }
        if matches:
            provenance["basedOn"] = [{"reference": f"Task/{matches[-1]['id']}"}]
        return self._chart.create(provenance)

    def _tick(self) -> str:
        self._clock += timedelta(seconds=1)
        return self._clock.isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise EhrError("Date or time is not valid.") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _patient_id(resource: dict[str, Any]) -> str:
    for key in ("subject", "patient", "for", "beneficiary"):
        reference = resource.get(key)
        if isinstance(reference, dict):
            value = reference.get("reference")
            if isinstance(value, str) and value.startswith("Patient/"):
                return value.split("/", 1)[1]
    raise EhrError("This record is not linked to a patient.")


def _with_workflow_tag(meta: dict[str, Any], code: str) -> dict[str, Any]:
    updated = dict(meta)
    tags = list(updated.get("tag", []))
    if not any(item.get("system") == WORKFLOW_SYSTEM and item.get("code") == code for item in tags):
        tags.append({"system": WORKFLOW_SYSTEM, "code": code})
    updated["tag"] = tags
    return updated


def _has_workflow_tag(meta: dict[str, Any], code: str) -> bool:
    return any(
        item.get("system") == WORKFLOW_SYSTEM and item.get("code") == code
        for item in meta.get("tag", [])
    )


def _task_action(task: dict[str, Any]) -> str | None:
    coding = task.get("code", {}).get("coding", [])
    return next(
        (str(item.get("code")) for item in coding if item.get("system") == ACTION_SYSTEM),
        None,
    )
