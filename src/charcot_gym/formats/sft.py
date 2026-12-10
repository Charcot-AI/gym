"""Project authorized structured conversations for supervised fine-tuning."""

from __future__ import annotations

from base64 import b64decode
from copy import deepcopy
from hashlib import sha256
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from charcot_gym.task import Task

Role = Literal["system", "user", "assistant", "tool"]


def _default_roles() -> dict[Role, list[str]]:
    return {
        "system": ["system"],
        "user": ["user"],
        "assistant": ["assistant"],
        "tool": ["tool"],
    }


class _SftConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["sft.chat"] = "sft.chat"
    schema_version: Literal["charcot.sft.chat/1"] = "charcot.sft.chat/1"


class _OpenAIConfig(_SftConfig):
    type: Literal["openai"] = "openai"


class _ChatTemplateConfig(_SftConfig):
    type: Literal["chat_template"]
    field_messages: str = Field(default="messages", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    roles: dict[Role, list[str]] = Field(default_factory=_default_roles)

    @model_validator(mode="after")
    def validate_mapping(self) -> Self:
        """Reject ambiguous mappings and collisions with configuration fields."""
        if self.field_messages in {"type", "field_messages", "roles", "kind", "schema_version"}:
            raise ValueError("field_messages collides with a format configuration field")
        aliases = [alias for values in self.roles.values() for alias in values]
        if (
            not self.roles
            or any(not values for values in self.roles.values())
            or any(not alias.strip() for alias in aliases)
            or len(set(aliases)) != len(aliases)
        ):
            raise ValueError("roles must map to distinct non-empty role aliases")
        return self


_CONFIG = TypeAdapter(Annotated[_OpenAIConfig | _ChatTemplateConfig, Field(discriminator="type")])


def _review_replay_images(messages: list[dict[str, Any]], task: Task | None) -> None:
    blocks = [
        block
        for message in messages
        if isinstance(content := message.get("content"), list)
        for block in content
        if isinstance(block, dict) and block.get("type") in {"image", "image_url"}
    ]
    if task is None:
        if blocks:
            raise ValueError("multimodal training requires the source task")
        return
    evidence = task.asset_evidence
    if evidence is None:
        return
    digests = set()
    for block in blocks:
        source = block.get("image_url")
        url = source.get("url") if isinstance(source, dict) else source
        prefix = "data:image/png;base64,"
        if not isinstance(url, str) or not url.startswith(prefix):
            raise ValueError("asset training replays require embedded PNGs")
        digests.add(sha256(b64decode(url.removeprefix(prefix), validate=True)).hexdigest())
    if digests != set(evidence.pages.values()):
        raise ValueError("training replay PNGs do not match the reviewed source task")


def project_sft_chat(  # noqa: PLR0913
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    split: str,
    authorized_for_training: bool,
    config: dict[str, Any] | None = None,
    task: Task | None = None,
) -> dict[str, Any]:
    """Export a public, authorized replay without tokenizing or applying a template."""
    if split != "public" or not authorized_for_training:
        raise ValueError("sft.chat requires a replay authorized for public training")
    if task is not None:
        if task.split != split:
            raise ValueError("training split does not match the replay task")
        task.require_publishable_gold()
    _review_replay_images(messages, task)
    settings = _CONFIG.validate_python({"type": "openai", **(config or {})})
    if isinstance(settings, _ChatTemplateConfig):
        mapped = deepcopy(messages)
        for message in mapped:
            role = message.get("role")
            if role not in settings.roles:
                raise ValueError(f"unmapped message role: {role!r}")
            message["role"] = settings.roles[role][0]
        return {
            "type": settings.type,
            settings.field_messages: mapped,
            "field_messages": settings.field_messages,
            "roles": settings.roles,
        }

    from langchain_core.messages import convert_to_openai_messages  # noqa: PLC0415
    from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: PLC0415

    return {
        "messages": convert_to_openai_messages(deepcopy(messages)),
        "tools": [convert_to_openai_tool(schema) for schema in tools],
    }
