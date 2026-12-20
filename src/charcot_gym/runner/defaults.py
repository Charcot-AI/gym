"""Generation defaults shared by evaluation entry points."""

from math import ceil

STANDARD_MAX_OUTPUT = 2048
HARD_MAX_OUTPUT = 16384
EPISODE_TIMEOUT = 600.0
REQUEST_TIMEOUT = 60.0
PANEL_EVENTS_PER_TIMEOUT = 5


def resolve_max_tokens(explicit: int | None, difficulty: str) -> int:
    """Choose the task tier's output limit unless explicitly overridden."""
    if explicit is not None:
        return explicit
    return HARD_MAX_OUTPUT if difficulty == "hard" else STANDARD_MAX_OUTPUT


def resolve_episode_timeout(episode_timeout_s: float, panel_events: int = 0) -> float:
    """Scale the episode timeout for a panel, which opens one session per event."""
    return episode_timeout_s * max(1, ceil(panel_events / PANEL_EVENTS_PER_TIMEOUT))
