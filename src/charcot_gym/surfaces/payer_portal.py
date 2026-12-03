"""Translate payer portal requests to registered payer actor events."""

from datetime import datetime

from charcot_gym.domain.actors import ActorContext, ActorEvent, respond
from charcot_gym.domain.policies import FhirResource


def requirements(context: ActorContext, *, clock: datetime, seed: int) -> FhirResource:
    """Retrieve the current plan questionnaire."""
    return respond(
        ActorEvent(kind="discover-requirements"), context, clock=clock, seed=seed
    ).resource


def request_authorization(
    claim: FhirResource,
    evidence: FhirResource,
    context: ActorContext,
    *,
    clock: datetime,
    seed: int,
) -> FhirResource:
    """Send an R5 Claim and QuestionnaireResponse to the payer for adjudication."""
    request = {
        "resourceType": "Parameters",
        "parameter": [
            {"name": "claim", "resource": claim},
            {"name": "response", "resource": evidence},
        ],
    }
    return respond(
        ActorEvent(kind="authorize", request=request), context, clock=clock, seed=seed
    ).resource
