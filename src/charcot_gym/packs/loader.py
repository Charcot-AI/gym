"""Resolve a local declarative pack before generating any tasks."""

from collections.abc import Iterable
from copy import deepcopy
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from charcot_gym.domain.access import (
    DEFAULT_REQUESTER,
    AccessPolicies,
    EpisodeAudit,
    RequesterContext,
)
from charcot_gym.domain.actors import ActorContext, ActorSpec, EventKind, Role
from charcot_gym.domain.policies import FhirResource, PolicyContext, PolicySpec, validate_policy
from charcot_gym.domain.store import PatientStore
from charcot_gym.fhir_store import FHIRStore
from charcot_gym.fhir_validation import require_valid_resource
from charcot_gym.world.export import WorldSlice, export_r5, outpatient_encounter
from charcot_gym.world.terminology import Terminology, canonical
from charcot_gym.world.trajectory import ActivityCatalog, PlanDefinition, simulate

Surface = Literal["fhir_tools", "document_inbox", "payer_portal"]
_ACTOR_BINDINGS: dict[EventKind, tuple[Role, Surface]] = {
    "ask-patient": ("patient", "fhir_tools"),
    "collect-evidence": ("clinician", "document_inbox"),
    "discover-requirements": ("payer", "payer_portal"),
    "authorize": ("payer", "payer_portal"),
}


class PathwaySpec(BaseModel):
    """An executable plan and the base FHIR resources for its world."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    plan: FhirResource
    initial_state: WorldSlice


class FamilySpec(BaseModel):
    """Bind a family to versioned world resources and named capabilities."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pathway: str
    surfaces: frozenset[Surface] = Field(min_length=1)
    policies: dict[EventKind, str]
    actors: dict[Role, str]
    readable: frozenset[str]
    writable: frozenset[str] = frozenset()
    access_policy: str = "permit-all"


class PackSpec(BaseModel):
    """The local pack schema; resource references never trigger remote resolution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    terminology: tuple[FhirResource, ...]
    pathways: tuple[PathwaySpec, ...]
    activities: tuple[FhirResource, ...]
    policy_artifacts: tuple[FhirResource, ...]
    policies: dict[str, PolicySpec]
    actors: dict[str, ActorSpec]
    surfaces: frozenset[Surface]
    families: dict[str, FamilySpec] = Field(min_length=1)


def _policy_artifacts(resources: Iterable[FhirResource]) -> dict[str, FhirResource]:
    artifacts = {}
    for resource in resources:
        require_valid_resource(resource)
        if resource["resourceType"] == "InsurancePlan":
            version = resource.get("meta", {}).get("versionId")
            if not version or not resource.get("id"):
                raise ValueError("InsurancePlan must have id and meta.versionId")
            key = f"InsurancePlan/{resource['id']}|{version}"
        elif resource["resourceType"] == "Questionnaire":
            key = canonical(resource)
        else:
            raise ValueError("Unsupported policy artifact")
        if key in artifacts:
            raise ValueError("Duplicate policy artifact")
        artifacts[key] = resource
    return artifacts


class Pack:
    """An isolated pack with all world and domain bindings resolved."""

    def __init__(self, spec: PackSpec, *, access_policies: AccessPolicies | None = None) -> None:
        self._spec = spec.model_copy(deep=True)
        self._access_policies = access_policies if access_policies is not None else AccessPolicies()
        self.id, self.version = spec.id, spec.version
        self.terminology = Terminology(self._spec.terminology)
        self._activities = ActivityCatalog(self._spec.activities, self.terminology)
        self._artifacts = _policy_artifacts(self._spec.policy_artifacts)
        self._pathways: dict[str, tuple[PlanDefinition, WorldSlice]] = {}
        for pathway in self._spec.pathways:
            plan = PlanDefinition.compile(pathway.plan, self._activities)
            if plan.reference in self._pathways:
                raise ValueError("Duplicate plan reference")
            outpatient_encounter(pathway.initial_state.bundle)
            FHIRStore(pathway.initial_state.bundle)
            self._pathways[plan.reference] = (plan, pathway.initial_state)
        for policy in self._spec.policies.values():
            validate_policy(policy, self._artifacts, self.terminology)
        for family in self._spec.families.values():
            self._check_family(family)

    def _check_family(self, family: FamilySpec) -> None:
        self._access_policies.resolve(family.access_policy)
        if family.pathway not in self._pathways or family.surfaces - self._spec.surfaces:
            raise ValueError("A family references an unknown pathway or surface")
        _, initial = self._pathways[family.pathway]
        PatientStore(
            FHIRStore(initial.bundle),
            subject="Patient/validation",
            readable=family.readable,
            writable=family.writable,
        )
        for role, actor in family.actors.items():
            spec = self._spec.actors.get(actor)
            if spec is None or spec.role != role:
                raise ValueError("A family actor binding does not resolve to its role")
        for event, policy in family.policies.items():
            role, surface = _ACTOR_BINDINGS[event]
            rule = self._spec.policies.get(policy)
            if (
                rule is None
                or rule.rule != event
                or role not in family.actors
                or (surface not in family.surfaces)
            ):
                raise ValueError(
                    "A family policy binding does not resolve to its surface and actor"
                )
        if {"collect-evidence", "authorize"} & family.policies.keys() and "Observation" not in (
            family.readable
        ):
            raise ValueError("Evidence policies require scoped Observation access")

    def family(self, name: str) -> FamilySpec:
        """Return a detached family configuration."""
        if name not in self._spec.families:
            raise ValueError("Unknown pack family")
        return self._spec.families[name].model_copy(deep=True)

    def world(self, family: str, *, seed: int, clock: datetime, at: datetime) -> WorldSlice:
        """Generate the family's R5 state with no I/O at simulation time."""
        plan, initial = self._pathways[self.family(family).pathway]
        return export_r5(
            simulate(plan, self._activities, seed=seed, clock=clock), at=at, initial_state=initial
        )

    def store(
        self,
        family: str,
        store: FHIRStore,
        *,
        subject: str,
        requester: RequesterContext = DEFAULT_REQUESTER,
        audit: EpisodeAudit | None = None,
    ) -> PatientStore:
        """Expose the family capabilities for an already-authorized patient."""
        config = self.family(family)
        return PatientStore(
            store,
            subject=subject,
            readable=config.readable,
            writable=config.writable,
            shared_resources=self._shared_resources(config),
            requester=requester,
            access_policy=self._access_policies.resolve(config.access_policy),
            audit=audit,
        )

    def open_store(self, family: str, bundle: dict[str, Any], *, seed: int = 0) -> FHIRStore:
        """Reopen a collection bundle with the family's local reference context."""
        return FHIRStore(
            bundle, seed=seed, shared_resources=self._shared_resources(self.family(family))
        )

    def _shared_resources(self, config: FamilySpec) -> Iterable[FhirResource]:
        _, initial = self._pathways[config.pathway]
        return (
            *self._spec.terminology,
            *self._spec.activities,
            *(pathway.plan for pathway in self._spec.pathways),
            *self._artifacts.values(),
            *(entry["resource"] for entry in initial.bundle["entry"]),
        )

    def actor_context(
        self,
        family: str,
        event: EventKind,
        store: PatientStore,
        *,
        clock: datetime,
    ) -> ActorContext:
        """Build a scoped actor input without handing the actor an episode or store."""
        config = self.family(family)
        role, surface = _ACTOR_BINDINGS[event]
        if surface not in config.surfaces or role not in config.actors:
            raise ValueError("Actor event is not permitted for this family")
        actor = config.actors[role]
        policy = None
        if event != "ask-patient":
            if event not in config.policies:
                raise ValueError("Actor event has no configured policy")
            spec = self._spec.policies[config.policies[event]]
            evidence: tuple[FhirResource, ...] = ()
            if event in {"collect-evidence", "authorize"}:
                evidence = tuple(
                    {
                        key: entry["resource"][key]
                        for key in (
                            "resourceType",
                            "subject",
                            "code",
                            "status",
                            "effectiveDateTime",
                            "valueQuantity",
                        )
                        if key in entry["resource"]
                    }
                    for entry in store.search("Observation").get("entry", [])
                    if any(
                        tuple(coding.get(key) for key in ("system", "version", "code"))
                        == spec.measurement.key
                        for coding in entry["resource"].get("code", {}).get("coding", [])
                    )
                )
            policy = PolicyContext(
                spec=spec,
                plan=deepcopy(self._artifacts[spec.plan]),
                questionnaire=deepcopy(self._artifacts[spec.questionnaire]),
                subject=store.subject,
                clock=clock,
                evidence=evidence,
            )
        return ActorContext(
            actor_id=actor, spec=self._spec.actors[actor], subject=store.subject, policy=policy
        )


def load_pack(path: Path, *, access_policies: AccessPolicies | None = None) -> Pack:
    """Load one caller-selected local pack file."""
    return Pack(PackSpec.model_validate_json(path.read_bytes()), access_policies=access_policies)


def outpatient_oncology() -> Pack:
    """Load the packaged outpatient oncology definitions."""
    data = files("charcot_gym").joinpath("data", "packs", "outpatient-oncology.json")
    return Pack(PackSpec.model_validate_json(data.read_bytes()))
