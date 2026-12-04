"""Generation defaults shared by evaluation entry points."""

STANDARD_MAX_OUTPUT = 2048
HARD_MAX_OUTPUT = 16384
EPISODE_TIMEOUT = 600.0
REQUEST_TIMEOUT = 60.0


def resolve_max_tokens(explicit: int | None, difficulty: str) -> int:
    """Choose the task tier's output limit unless explicitly overridden."""
    if explicit is not None:
        return explicit
    return HARD_MAX_OUTPUT if difficulty == "hard" else STANDARD_MAX_OUTPUT
