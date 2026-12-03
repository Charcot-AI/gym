from __future__ import annotations

import pytest

from charcot_gym.formats import project_sft_chat

MESSAGES = [
    {"role": "user", "content": "Look up synthetic record S1."},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "call_s1", "name": "lookup", "args": {"record": "S1"}, "type": "tool_call"}
        ],
    },
    {"role": "tool", "tool_call_id": "call_s1", "content": "Found S1."},
]
TOOL = {"title": "lookup", "type": "object", "properties": {"record": {"type": "string"}}}


def test_openai_projection_converts_the_structured_tool_call() -> None:
    row = project_sft_chat(MESSAGES, [TOOL], split="public", authorized_for_training=True)
    assert set(row) == {"messages", "tools"}
    assert row["messages"][1]["tool_calls"] == [
        {
            "id": "call_s1",
            "type": "function",
            "function": {"name": "lookup", "arguments": '{"record": "S1"}'},
        }
    ]
    assert row["messages"][2] == MESSAGES[2]
    assert row["tools"][0]["function"]["name"] == "lookup"


def test_chat_template_projection_only_maps_the_messages() -> None:
    roles = {"user": ["human"], "assistant": ["agent"], "tool": ["tool"]}
    row = project_sft_chat(
        MESSAGES,
        [TOOL],
        split="public",
        authorized_for_training=True,
        config={"type": "chat_template", "field_messages": "turns", "roles": roles},
    )
    assert set(row) == {"type", "field_messages", "roles", "turns"}
    assert row["field_messages"] == "turns"
    assert row["roles"] == roles
    assert [msg["role"] for msg in row["turns"]] == ["human", "agent", "tool"]
    assert row["turns"][1]["tool_calls"] == MESSAGES[1]["tool_calls"]
    assert MESSAGES[1]["role"] == "assistant"


@pytest.mark.parametrize(
    "config",
    [
        {"schema_version": "unknown"},
        {"type": "untrusted.module"},
        {"type": "chat_template", "field_messages": "roles"},
        {"type": "chat_template", "roles": {"user": ["same"], "assistant": ["same"]}},
        {"type": "chat_template", "roles": {"user": ["user"]}},
    ],
)
def test_sft_projection_rejects_invalid_configuration(config: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        project_sft_chat(
            MESSAGES, [TOOL], split="public", authorized_for_training=True, config=config
        )


@pytest.mark.parametrize(("split", "approved"), [("private", True), ("public", False)])
def test_sft_projection_rejects_unauthorized_replays(split: str, approved: bool) -> None:
    with pytest.raises(ValueError, match="authorized for public training"):
        project_sft_chat(MESSAGES, [TOOL], split=split, authorized_for_training=approved)
