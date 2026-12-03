"""Render scoped actor evidence as an inbox attachment."""

from dataclasses import dataclass
from datetime import datetime

from charcot_gym.domain.actors import ActorContext, ActorEvent, respond
from charcot_gym.domain.policies import FhirResource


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
