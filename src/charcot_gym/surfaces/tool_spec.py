"""Tool specifications shared by surface tool handlers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Any

from charcot_gym.clinical_case import CaseEpisode
from charcot_gym.fhir_store import FHIRStore
from charcot_gym.panel_episode import PanelEpisode

ToolHandler = Callable[[FHIRStore, Mapping[str, Any]], Any]


EnvironmentToolHandler = Callable[[Mapping[str, Any], Mapping[str, Any]], Any]


CaseToolHandler = Callable[[CaseEpisode, FHIRStore, Mapping[str, Any]], Any]
PanelToolHandler = Callable[[PanelEpisode, Mapping[str, Any]], Any]


class ToolExecutionError(ValueError):
    """An action that cannot be executed under the task tool contract."""

    pass


class ToolSpec:
    """A tool definition and its FHIR-store handler."""

    def __init__(  # noqa: PLR0913
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolHandler,
        environment_handler: EnvironmentToolHandler | None = None,
        *,
        case_handler: CaseToolHandler | None = None,
        panel_handler: PanelToolHandler | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.parameters = parameters
        self.handler = handler
        self.environment_handler = environment_handler
        self.case_handler = case_handler
        self.panel_handler = panel_handler

    def schema(self) -> dict[str, Any]:
        """Return the OpenAI function-calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": deepcopy(self.parameters),
            },
        }


def environment_data(environment: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """Return one mapping section of task environment data."""
    value = environment.get(key, {})
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} data is unavailable")
    return value


def context_only(_store: FHIRStore, _arguments: Mapping[str, Any]) -> Any:
    """Reject store-only execution of tools that need task context."""
    raise ValueError("tool requires task environment data")
