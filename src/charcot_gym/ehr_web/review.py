"""Transitions available during synthetic chart review."""

from dataclasses import dataclass
from typing import Any

WORKFLOW_SYSTEM = "https://charcot-gym.example/ehr-workflow"


@dataclass(frozen=True)
class ChartAction:
    panel: str
    resource_type: str
    label: str
    field: str = ""
    before: str = ""
    after: str = ""
    system: str = ""

    def apply(self, resource: dict[str, Any], action: str) -> dict[str, Any] | None:
        if self.system:
            value = resource.get(self.field, {}).get("coding", [])
            if not any(
                coding.get("system") == self.system and coding.get("code") == self.before
                for coding in value
            ):
                return None
            change = {"coding": [{"system": self.system, "code": self.after}]}
            return {**resource, self.field: change}
        if self.field:
            if resource.get(self.field) != self.before:
                return None
            return {**resource, self.field: self.after}
        meta = resource.get("meta", {})
        tags = meta.get("tag", [])
        marker = {"system": WORKFLOW_SYSTEM, "code": action}
        if resource.get("status") != self.before or marker in tags:
            return None
        return {**resource, "meta": {**meta, "tag": [*tags, marker]}}


CHART_ACTIONS = {
    "medication_reconciled": ChartAction(
        "medications", "MedicationRequest", "Mark reconciled", before="active"
    ),
    "allergy_confirmed": ChartAction(
        "problems",
        "AllergyIntolerance",
        "Confirm allergy",
        "verificationStatus",
        "unconfirmed",
        "confirmed",
        "http://terminology.hl7.org/CodeSystem/allergyintolerance-verification",
    ),
    "problem_resolved": ChartAction(
        "problems",
        "Condition",
        "Mark resolved",
        "clinicalStatus",
        "active",
        "resolved",
        "http://terminology.hl7.org/CodeSystem/condition-clinical",
    ),
    "result_reviewed": ChartAction("results", "Observation", "Mark reviewed", before="final"),
    "appointment_booked": ChartAction(
        "appointments", "Appointment", "Book slot", "status", "proposed", "booked"
    ),
}
