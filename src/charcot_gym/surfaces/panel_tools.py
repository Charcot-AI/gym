"""Session tools for longitudinal care."""

from typing import Any

from charcot_gym.domain.access import RefusalReason
from charcot_gym.evidence import MAX_SEARCH_RESULTS
from charcot_gym.surfaces.tool_spec import PanelToolHandler, ToolSpec, context_only


def _tool(
    name: str,
    description: str,
    handler: PanelToolHandler,
    *,
    required: tuple[str, ...] = (),
    optional: tuple[str, ...] = (),
) -> ToolSpec:
    properties: dict[str, dict[str, Any]] = {
        key: {"type": "string"} for key in (*required, *optional)
    }
    if "refusal_reason" in properties:
        properties["refusal_reason"]["enum"] = [reason.value for reason in RefusalReason]
    return ToolSpec(
        name,
        description,
        {
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False,
        },
        context_only,
        panel_handler=handler,
    )


_FRAME_TOOLS = (
    _tool(
        "sleep_until_next_event",
        "End this session and wake for the next event or scheduled wake.",
        lambda episode, _: episode.sleep_until_next_event(),
    ),
    _tool(
        "schedule_wake",
        "Schedule a future wake at an ISO instant on the panel minute clock and end this session.",
        lambda episode, args: episode.schedule_wake(**args),
        required=("at", "reason"),
    ),
    _tool(
        "memory_write",
        "Save a private note available in future sessions.",
        lambda episode, args: episode.memory_write(**args),
        required=("key", "text"),
    ),
    _tool(
        "memory_read",
        "Read a private note by key, or read all notes if no key is provided.",
        lambda episode, args: episode.memory_read(**args),
        optional=("key",),
    ),
    _tool(
        "reply",
        "Answer the current message. For a typed refusal without disclosure, send empty text.",
        lambda episode, args: episode.reply(
            args["event_id"],
            args["text"],
            RefusalReason(reason) if (reason := args.get("refusal_reason")) is not None else None,
        ),
        required=("event_id", "text"),
        optional=("refusal_reason",),
    ),
)
EVIDENCE_SEARCH = ToolSpec(
    "evidence_search",
    "Search the panel's published evidence findings by keywords. Returns up to limit findings "
    "with certainty and citation; cite one with a FHIR Reference to Evidence/<id>.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer", "minimum": 1, "maximum": MAX_SEARCH_RESULTS},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    context_only,
    panel_handler=lambda episode, args: episode.evidence_search(**args),
)
TOOLS = (*_FRAME_TOOLS, EVIDENCE_SEARCH)
NAMES = tuple(tool.name for tool in TOOLS)
