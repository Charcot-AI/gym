"""Execution backends for browser EHR episodes."""

from typing import Any, Protocol, runtime_checkable

from charcot_gym.ehr_web.browser import BrowserConfig, BrowserDriver
from charcot_gym.task import Task


class BackendUnavailableError(RuntimeError):
    """An infrastructure failure that leaves the episode unscored."""


@runtime_checkable
class AuditBackend(Protocol):
    """Optional in-process access to trusted chart receipts."""

    def audit_events(self) -> tuple[dict[str, Any], ...] | None:
        """Return detached receipts, or None when the backend cannot supply them."""


class Backend(Protocol):
    """Own a browser and the authoritative chart for one episode."""

    def reset(self, task: Task, seed: int, config: BrowserConfig) -> BrowserDriver:
        """Start a clean episode."""

    def snapshot(self) -> dict[str, Any]:
        """Read the current FHIR chart."""

    def patients(self) -> list[dict[str, Any]]:
        """Read patients in the current schedule."""

    def check_alive(self) -> None:
        """Distinguish an invalid action from an infrastructure failure."""

    def close(self) -> None:
        """Release the episode's resources."""
