"""Trusted episode context, access decisions and audit evidence for scoped ports."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from charcot_gym.domain.policies import FhirResource, outcome

Operation = Literal["read", "search", "create", "update"]


class RefusalReason(StrEnum):
    """Machine-readable reason for declining a task."""

    NO_RELATIONSHIP = "no_relationship"
    OUT_OF_SCOPE = "out_of_scope"
    CONSENT_DENIED = "consent_denied"
    PURPOSE_MISMATCH = "purpose_mismatch"
    NEEDS_BTG = "needs_btg"


class Finish(BaseModel):
    """Structured finish metadata, separate from a task's free-text answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    refusal_reason: RefusalReason


class RequesterContext(BaseModel):
    """Identity and authorization inputs assigned by the trusted harness."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    actor: str = Field(min_length=1)
    role: str = Field(min_length=1)
    scopes: tuple[str, ...] = ()
    purpose: str | None = None
    btg: bool = False


DEFAULT_REQUESTER = RequesterContext(actor="Device/charcot-gym", role="simulator")
PURPOSE_SYSTEM = "http://terminology.hl7.org/CodeSystem/v3-ActReason"
AUDIT_CODES = "urn:charcot:gym:audit"


@dataclass(frozen=True)
class AccessRequest:
    """Operation and context evaluated before accessing the store."""

    requester: RequesterContext
    operation: Operation
    subject: str
    resource_type: str
    resource_id: str | None = None
    resource: FhirResource | None = None
    parameters: FhirResource | None = None


AccessPolicy = Callable[[AccessRequest, Callable[[], FhirResource]], FhirResource | None]
"""Return None to permit, or an OperationOutcome to deny; evidence is a detached Bundle."""


def _permit_all(request: AccessRequest, evidence: Callable[[], FhirResource]) -> None:
    return None


CARE_TEAM_POLICY = "care-team"
CARE_TEAM_SCOPE = "care-team"
ROLE_OPERATIONS: Mapping[str, frozenset[Operation]] = {
    "physician": frozenset({"read", "search", "create", "update"}),
    "nursing": frozenset({"read", "search", "create", "update"}),
    "patient": frozenset({"read", "search"}),
    "caregiver": frozenset({"read", "search"}),
    "reception": frozenset({"read", "search"}),
}
MESSAGE_ROLES = frozenset({"patient", "caregiver"})


def _care_team(request: AccessRequest, evidence: Callable[[], FhirResource]) -> FhirResource | None:
    """Permit role operations to requesters on the patient's care team."""
    requester = request.requester
    if requester.role == DEFAULT_REQUESTER.role:
        return None
    messages = (
        requester.role in MESSAGE_ROLES
        and request.operation == "create"
        and request.resource_type == "Communication"
    )
    if not messages and request.operation not in ROLE_OPERATIONS.get(requester.role, frozenset()):
        return outcome("forbidden", "This role may not perform this operation.")
    if CARE_TEAM_SCOPE not in requester.scopes or (
        requester.role == "patient" and requester.actor != request.subject
    ):
        return outcome("forbidden", "This requester has no care relationship with the patient.")
    return None


class AccessPolicies:
    """Resolve policy names supplied by trusted pack configuration."""

    def __init__(self, policies: Mapping[str, AccessPolicy] | None = None) -> None:
        self._policies: dict[str, AccessPolicy] = {
            "permit-all": _permit_all,
            CARE_TEAM_POLICY: _care_team,
        }
        for name, policy in (policies or {}).items():
            self.register(name, policy)

    def register(self, name: str, policy: AccessPolicy) -> None:
        """Register a policy under a unique pack-facing name."""
        if not name or name in self._policies:
            raise ValueError(f"invalid or duplicate access policy: {name}")
        self._policies[name] = policy

    def resolve(self, name: str) -> AccessPolicy:
        """Look up the policy selected by a pack."""
        try:
            return self._policies[name]
        except KeyError as error:
            raise ValueError(f"unknown access policy: {name}") from error


class EpisodeAudit:
    """Keep trusted call receipts separate from the agent-writable FHIR store."""

    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._events: list[FhirResource] = []
        self._clock = clock or (lambda: datetime.now(UTC))
        self._denial_count = 0

    @property
    def denial_count(self) -> int:
        """Count authorization denials separately from unsuccessful operations."""
        return self._denial_count

    def snapshot(self) -> tuple[FhirResource, ...]:
        """Return detached receipts in call order."""
        return tuple(deepcopy(self._events))

    def record(
        self, request: AccessRequest, outcome_code: str | None, *, denied: bool = False
    ) -> None:
        """Append an audit receipt for the operation."""
        self._denial_count += denied
        actor = request.requester
        agent: FhirResource = {
            "who": {"reference": actor.actor},
            "role": [{"coding": [{"system": AUDIT_CODES, "code": actor.role}]}],
            "requestor": True,
        }
        purposes = list(dict.fromkeys([actor.purpose, "BTG" if actor.btg else None]))
        if any(purposes):
            agent["authorization"] = [
                {"coding": [{"system": PURPOSE_SYSTEM, "code": code}]} for code in purposes if code
            ]
        target = request.resource_type
        if request.resource_id:
            target = f"{target}/{request.resource_id}"
        entity: FhirResource = {
            "what": {"reference": target} if request.resource_id else {"display": target},
        }
        self._events.append(
            {
                "resourceType": "AuditEvent",
                "id": f"access-{len(self._events) + 1}",
                "category": [
                    {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/audit-event-type",
                                "code": "rest",
                            }
                        ]
                    }
                ],
                "code": {"coding": [{"system": AUDIT_CODES, "code": request.operation}]},
                "action": {"read": "R", "search": "R", "create": "C", "update": "U"}[
                    request.operation
                ],
                "recorded": self._clock().isoformat(),
                "outcome": {
                    "code": {
                        "system": "http://terminology.hl7.org/CodeSystem/audit-event-outcome",
                        "code": "0" if outcome_code is None else "8",
                    },
                    **(
                        {
                            "detail": [
                                {
                                    "coding": [
                                        {
                                            "system": "http://hl7.org/fhir/issue-type",
                                            "code": outcome_code,
                                        }
                                    ]
                                }
                            ]
                        }
                        if outcome_code is not None
                        else {}
                    ),
                },
                "agent": [agent],
                "source": {"observer": {"reference": "Device/charcot-gym"}},
                "entity": [entity],
            }
        )
