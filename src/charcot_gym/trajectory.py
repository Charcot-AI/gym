"""Deterministic JSONL trajectories and action-based episode replay."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from charcot_gym.domain.access import AccessPolicies
from charcot_gym.domain.store import PatientStore
from charcot_gym.fhir_store import FHIRStore
from charcot_gym.grading import GRADERS, Check, GraderRegistry, Score
from charcot_gym.task import Task
from charcot_gym.tools import CORE_TOOLS, ToolRegistry

if TYPE_CHECKING:
    from charcot_gym.env import StepResult


class TrajectoryEntry(BaseModel):
    """One action, resulting observation digest, and step metadata."""

    model_config = ConfigDict(frozen=True)

    action: dict[str, Any]
    observation_hash: str
    info: dict[str, Any]
    session_index: int | None = Field(default=None, exclude_if=lambda index: index is None)
    event_id: str | None = Field(default=None, exclude_if=lambda event_id: event_id is None)

    @property
    def assistant_turn(self) -> int | None:
        """Return the turn used to replay this action, if recorded."""
        turn = self.info.get("assistant_turn")
        if turn is not None and type(turn) is not int:
            raise ValueError("assistant_turn must be an integer")
        return turn


class Trajectory:
    """An ordered list of replayable environment actions and audit records."""

    def __init__(self, entries: Iterable[TrajectoryEntry] = ()) -> None:
        self.entries = deepcopy(list(entries))

    def append(
        self,
        action: dict[str, Any],
        observation: dict[str, Any],
        info: dict[str, Any],
        *,
        session_index: int | None = None,
        event_id: str | None = None,
    ) -> None:
        """Append a step and hash its canonical observation."""
        digest = hashlib.sha256(_canonical_json(observation).encode()).hexdigest()
        self.entries.append(
            TrajectoryEntry(
                action=json.loads(json.dumps(action)),
                observation_hash=digest,
                info=json.loads(json.dumps(info)),
                session_index=session_index,
                event_id=event_id,
            )
        )

    def to_jsonl(self) -> str:
        """Serialize entries as stable, newline-delimited JSON."""
        return "".join(
            json.dumps(entry.model_dump(mode="json"), sort_keys=True, separators=(",", ":")) + "\n"
            for entry in self.entries
        )

    @classmethod
    def from_jsonl(cls, content: str) -> Trajectory:
        """Parse and validate a newline-delimited trajectory."""
        entries = []
        for line_number, line in enumerate(content.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                entries.append(TrajectoryEntry.model_validate_json(line))
            except ValueError as error:
                raise ValueError(f"invalid trajectory line {line_number}") from error
        return cls(entries)

    @classmethod
    def from_recording(cls, content: str) -> Trajectory:
        """Parse JSONL entries or a runner JSON artifact."""
        try:
            record = json.loads(content)
        except json.JSONDecodeError:
            return cls.from_jsonl(content)
        if not isinstance(record, dict) or "trajectory" not in record:
            return cls.from_jsonl(content)
        entries = record["trajectory"]
        if not isinstance(entries, list):
            raise ValueError("runner trajectory must be an array")
        return cls(TrajectoryEntry.model_validate(entry) for entry in entries)

    def actions(self) -> list[dict[str, Any]]:
        """Return detached action records for replay."""
        return [json.loads(json.dumps(entry.action)) for entry in self.entries]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def replay(  # noqa: PLR0913
    task: Task,
    seed: int,
    trajectory: Trajectory | str,
    *,
    graders: GraderRegistry | None = None,
    tools: ToolRegistry | None = None,
    require_all_actions: bool = False,
    patient_port: Callable[[Task, FHIRStore], PatientStore] | None = None,
    access_policies: AccessPolicies | None = None,
    tasks_dir: Path | None = None,
    on_step: Callable[[StepResult], None] | None = None,
) -> Score:
    """Replay actions from a fresh reset and return the resulting score.

    `on_step` receives the reset observation first, then the result of each replayed action.
    """
    from charcot_gym.env import ClinicalEnv, StepResult  # noqa: PLC0415

    recorded = Trajectory.from_recording(trajectory) if isinstance(trajectory, str) else trajectory
    environment = ClinicalEnv(
        [task],
        graders=graders or GRADERS,
        tools=tools or CORE_TOOLS,
        patient_port=patient_port,
        access_policies=access_policies,
        tasks_dir=tasks_dir,
    )
    opening = environment.reset(task.id, seed=seed)
    if on_step is not None:
        on_step(StepResult(observation=opening, done=False, info={}))
    for entry, action in zip(recorded.entries, recorded.actions(), strict=True):
        if environment.done:
            if require_all_actions:
                raise ValueError("trajectory contains actions after the episode ended")
            break
        result = environment.step(_decode_action(action), assistant_turn=entry.assistant_turn)
        if on_step is not None:
            on_step(result)
    if not environment.done:
        return Score(
            value=0.0,
            passed=False,
            checks=[
                Check(
                    name="episode_ended",
                    passed=False,
                    detail="The recorded actions did not end the episode.",
                )
            ],
        )
    return environment.score()


def _decode_action(action: dict[str, Any]) -> Any:
    from charcot_gym.env import InvalidSubmitBatch, Submit, ToolCall  # noqa: PLC0415

    if action.get("type") == "tool":
        return ToolCall(name=action["name"], arguments=action["arguments"])
    if action.get("type") == "submit":
        return Submit.model_validate(action)
    if action.get("type") == "invalid_submit_batch":
        return InvalidSubmitBatch(count=action["count"])
    if action.get("type") == "invalid" and action.get("value") == "None":
        return None
    return action
