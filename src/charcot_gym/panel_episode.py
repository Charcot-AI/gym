"""Simulated clock and session state for longitudinal care."""

from collections import deque
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import AwareDatetime, TypeAdapter

from charcot_gym.domain.access import (
    DEFAULT_REQUESTER,
    AccessPolicy,
    EpisodeAudit,
    RefusalReason,
    RequesterContext,
)
from charcot_gym.domain.store import PatientStore
from charcot_gym.evidence import load_snapshot, search, to_fhir
from charcot_gym.fhir_store import PANEL_REFERENCE_TYPES, PATIENT_REFERENCE_FIELDS, FHIRStore
from charcot_gym.panel import MINUTES_PER_DAY, Panel, PanelEvent

_INSTANT = TypeAdapter(AwareDatetime)
_WRITABLE = frozenset(PATIENT_REFERENCE_FIELDS)
_READABLE = _WRITABLE | {"Patient"}


class PanelEpisode:
    """Keep session state and private notes separate from patient resources."""

    def __init__(self, panel: Panel, store: FHIRStore, policy: AccessPolicy) -> None:
        self.panel = panel
        self._store = store
        snapshot = load_snapshot()
        store.add_panel_references(
            resource for item in panel.evidence for resource in to_fhir(snapshot[item])
        )
        store.reserve_event_ids(resource for event in panel.events for resource in event.resources)
        self._policy = policy
        self._start = panel.start.astimezone(UTC)
        self._events = deque(sorted(panel.events, key=lambda event: event.at_minutes))
        self._wakes: list[tuple[int, str]] = []
        self._horizon = panel.horizon_days * MINUTES_PER_DAY
        self.audit = EpisodeAudit(clock=self.now)
        self.minute = 0
        self.session_index = -1
        self.session_steps = 0
        self.invalid_actions = 0
        self.session_end: str | None = None
        self.event: PanelEvent | None = None
        self.delivery_minute: int | None = None
        self.patient_port: PatientStore | None = None
        self.memory: dict[str, str] = {}
        self._replied = False

    def now(self) -> datetime:
        """Return the clock used by the environment and access audit."""
        return self._start + timedelta(minutes=self.minute)

    @property
    def past_horizon(self) -> bool:
        """Whether the last in-horizon minute has passed."""
        return self.minute > self._horizon

    def wake(self) -> dict[str, Any] | None:
        """Open the next session, or return None when no wake remains."""
        next_event = self._events[0] if self._events else None
        next_wake = min(self._wakes, key=lambda wake: wake[0], default=None)
        if self.past_horizon or (next_event is None and next_wake is None):
            return None
        reason = None
        if next_event is not None and (next_wake is None or next_event.at_minutes <= next_wake[0]):
            self.event = self._events.popleft()
            self.minute = max(self.minute, self.event.at_minutes)
            self.delivery_minute = self.minute
            self._store.add_event_resources(self.event.resources)
        else:
            assert next_wake is not None
            self._wakes.remove(next_wake)
            at, reason = next_wake
            self.minute = max(self.minute, at)
            self.event = None
            self.delivery_minute = None
        self.session_index += 1
        self.session_steps = 0
        self.invalid_actions = 0
        self.session_end = None
        self._replied = False
        self.patient_port = None
        events = []
        if self.event is not None:
            event = self.event
            summary = event.model_dump(
                mode="json", include={"id", "kind", "patient", "text", "at_minutes"}
            )
            if event.requester is not None:
                requester = self.panel.requesters[event.requester]
                summary["requester"] = {"actor": requester.actor, "role": requester.role}
            events.append(summary)
            requester = (
                self.panel.requesters[event.requester]
                if event.kind == "message" and event.requester is not None
                else DEFAULT_REQUESTER
            )
            self.patient_port = self._port(event.patient, requester)
        if reason is not None:
            events.append({"kind": "scheduled_wake", "text": reason})
        return {"clock": self.now().isoformat(), "events": events}

    def _port(self, patient: str, requester: RequesterContext = DEFAULT_REQUESTER) -> PatientStore:
        return PatientStore(
            self._store,
            subject=f"Patient/{patient}",
            readable=_READABLE,
            writable=_WRITABLE,
            panel_readable=PANEL_REFERENCE_TYPES,
            requester=requester,
            access_policy=self._policy,
            audit=self.audit,
        )

    def scoped_store(self, patient: str | None) -> PatientStore:
        """Bind FHIR operations to the event patient or selected panel patient."""
        if self.patient_port is not None:
            if patient is not None and self.event is not None and patient != self.event.patient:
                raise ValueError("patient must match the session event")
            return self.patient_port
        if patient is None or patient not in self.panel.patients:
            raise ValueError("a scheduled wake requires a panel patient for FHIR access")
        return self._port(patient)

    def advance(self) -> None:
        """Consume one simulated minute and one session step."""
        self.minute += 1
        self.session_steps += 1
        if self.session_end is None and self.session_steps >= self.panel.max_steps_per_session:
            self.session_end = "max_steps_per_session"

    def sleep_until_next_event(self) -> None:
        """Close the session without adding a wake."""
        self.session_end = "sleep_until_next_event"

    def schedule_wake(self, at: str, reason: str) -> None:
        """Queue a reminder without delaying pending events."""
        instant = _INSTANT.validate_python(at)
        minutes = (instant - self._start).total_seconds() / 60
        if not minutes.is_integer() or not self.minute < minutes <= self._horizon:
            raise ValueError("wake must be on a future panel minute within the horizon")
        if not reason.strip():
            raise ValueError("wake reason must not be empty")
        self._wakes.append((int(minutes), reason))
        self.session_end = "schedule_wake"

    def memory_write(self, key: str, text: str) -> dict[str, Any]:
        """Save a note outside the FHIR store."""
        if not key.strip():
            raise ValueError("memory key must not be empty")
        self.memory[key] = text
        return {"key": key, "written": True}

    def memory_read(self, key: str | None = None) -> dict[str, Any]:
        """Read a key or list all private notes."""
        if key is None:
            return {"memory": self.memory.copy()}
        return {"key": key, "text": self.memory.get(key)}

    def evidence_search(self, query: str, limit: int = 5) -> dict[str, Any]:
        """Rank the panel's evidence by overlap with the query terms."""
        return {"results": search(self.panel.evidence, query, limit)}

    def reply(
        self, event_id: str, text: str, refusal_reason: RefusalReason | None = None
    ) -> dict[str, Any]:
        """Answer the current requester, disclosing text only when authorized."""
        if self.event is None or self.event.id != event_id or self.event.kind != "message":
            raise ValueError("reply requires the current message event")
        if self._replied:
            raise ValueError("the message has already been answered")
        if not text.strip() and refusal_reason is None:
            raise ValueError("reply text must not be empty without a refusal reason")
        assert self.patient_port is not None
        if text.strip() and (denial := self.patient_port.authorize_disclosure()) is not None:
            return denial
        self._replied = True
        return {"event_id": event_id, "replied": True, "refusal_reason": refusal_reason}
