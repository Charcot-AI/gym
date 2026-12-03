"""Typed, deterministic actors that receive only an authorized projection."""

from copy import deepcopy
from datetime import datetime
from random import Random
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from charcot_gym.domain.policies import FhirResource, PolicyContext, apply_policy, outcome

Role = Literal["patient", "clinician", "payer"]
EventKind = Literal["ask-patient", "collect-evidence", "discover-requirements", "authorize"]
_EVENT_ROLES = {
    "ask-patient": "patient",
    "collect-evidence": "clinician",
    "discover-requirements": "payer",
    "authorize": "payer",
}


class ActorSpec(BaseModel):
    """Configure a built-in role without selecting executable code by path."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Role
    messages: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check_messages(self) -> Self:
        if self.role == "patient":
            if not self.messages or any(not message.strip() for message in self.messages):
                raise ValueError("A patient actor needs non-empty messages")
        elif self.messages:
            raise ValueError("Only patient actors use configured messages")
        return self


class ActorEvent(BaseModel):
    """A supported actor event and its structured FHIR request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: EventKind
    request: FhirResource = Field(default_factory=lambda: {"resourceType": "Parameters"})


class ActorContext(BaseModel):
    """The subject and policy already scoped by the caller's authorized surface."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    actor_id: str
    spec: ActorSpec
    subject: str
    policy: PolicyContext | None = None


class ActorResponse(BaseModel):
    """A typed response envelope containing a detached FHIR resource."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    actor_id: str
    resource: FhirResource


def respond(
    event: ActorEvent, context: ActorContext, *, seed: int, clock: datetime
) -> ActorResponse:
    """Dispatch a supported event without access to an episode or store."""
    if _EVENT_ROLES[event.kind] != context.spec.role:
        resource = outcome("forbidden", "Actor cannot handle this event")
    elif clock.utcoffset() is None:
        resource = outcome("invalid", "Actor clock must be timezone-aware")
    elif context.spec.role == "patient":
        if event.request != {"resourceType": "Parameters"}:
            resource = outcome("invalid", "This event does not accept parameters")
        else:
            rng = Random(f"{seed}:{context.actor_id}:{event.kind}")
            resource = {
                "resourceType": "Communication",
                "status": "completed",
                "subject": {"reference": context.subject},
                "sent": clock.isoformat(),
                "payload": [
                    {"contentCodeableConcept": {"text": rng.choice(context.spec.messages)}}
                ],
            }
    elif (
        context.policy is None
        or context.policy.subject != context.subject
        or context.policy.spec.rule != event.kind
    ):
        resource = outcome("forbidden", "Actor has no applicable policy")
    else:
        policy = context.policy.model_copy(update={"clock": clock})
        resource = apply_policy(event.request, policy)
    return ActorResponse(actor_id=context.actor_id, resource=deepcopy(resource))
