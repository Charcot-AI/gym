"""Generation defaults shared by evaluation entry points."""

from math import ceil

# Explicit settings for reproducing earlier evaluation protocols, not runner defaults.
STANDARD_MAX_OUTPUT = 2048
HARD_MAX_OUTPUT = 16384

EPISODE_TIMEOUT = 600.0
REQUEST_TIMEOUT = 60.0
PANEL_EVENTS_PER_TIMEOUT = 5


def resolve_max_tokens(explicit: int | None, difficulty: str) -> int | None:
    """Leave the output limit to the provider for every difficulty unless specified."""
    return explicit


def resolve_episode_timeout(episode_timeout_s: float, panel_events: int = 0) -> float:
    """Scale the episode timeout for a panel, which opens one session per event."""
    return episode_timeout_s * max(1, ceil(panel_events / PANEL_EVENTS_PER_TIMEOUT))
