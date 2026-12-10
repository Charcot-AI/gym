"""Project authorized structured conversations for supervised fine-tuning."""

from __future__ import annotations

from base64 import b64decode
from collections.abc import Iterable, Iterator
from copy import deepcopy
from hashlib import sha256
from typing import Annotated, Any, Literal, Self
from urllib.parse import unquote_to_bytes

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from charcot_gym.images import ASSET_PNG_SHA256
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


def _content_blocks(messages: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    for message in messages:
        if isinstance(content := message.get("content"), list):
            for block in content:
                if isinstance(block, dict):
                    yield block
                    if block.get("type") == "tool_result":
                        yield from _content_blocks([block])


def _image_payload(block: dict[str, Any]) -> tuple[bool, str | bytes | None]:
    if "image_url" in block:
        source = block["image_url"]
        return True, source.get("url") if isinstance(source, dict) else source
    if isinstance(image := block.get("image"), dict):
        source = image.get("source")
        data = source.get("bytes") if isinstance(source, dict) else None
        return True, data if isinstance(data, bytes) else None
    if isinstance(file := block.get("file"), dict):
        url = file.get("file_data")
        return isinstance(url, str) and url.lower().startswith("data:image/"), url
    image_block = block.get("type") in {"image", "input_image", "media"}
    url = block.get("url")
    if isinstance(url, str):
        return image_block or url.lower().startswith("data:image/"), url
    source = block.get("source")
    if isinstance(source, dict) and source.get("type") == "base64":
        data = source.get("data")
    elif "base64" in block or block.get("source_type") == "base64" or image_block:
        data = block.get("data", block.get("base64"))
    else:
        data = None
    if isinstance(data, str):
        return image_block, f"data:;base64,{data}"
    return image_block, data if isinstance(data, bytes) else None


def _png_digest(payload: str | bytes | None) -> str | None:
    if isinstance(payload, str) and payload[:5].lower() == "data:":
        header, separator, encoded = payload.partition(",")
        if not separator:
            return None
        try:
            payload = unquote_to_bytes(encoded)
            if header.lower().endswith(";base64"):
                payload = b64decode(b"".join(payload.split()), validate=True)
        except ValueError:
            return None
    if isinstance(payload, bytes) and payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return sha256(payload).hexdigest()
    return None


def _image_digests(blocks: Iterable[dict[str, Any]]) -> set[str | None]:
    digests: set[str | None] = set()
    for block in blocks:
        image, payload = _image_payload(block)
        digest = _png_digest(payload)
        if image or digest is not None:
            digests.add(digest)
    return digests


def _review_replay_images(
    blocks: Iterable[dict[str, Any]], task: Task | None, cohort_hashes: set[str], *, marked: bool
) -> None:
    evidence = task.asset_evidence if task is not None else None
    if not (evidence or marked or cohort_hashes):
        return
    digests = _image_digests(blocks)
    if not (evidence or marked or cohort_hashes.intersection(digests)):
        return
    if task is None or evidence is None:
        raise ValueError("asset-backed training requires the source task")
    task.require_publishable_gold()
    if None in digests:
        raise ValueError("asset training replays require embedded PNGs")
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
    asset_cohort: Iterable[Task] = (),
) -> dict[str, Any]:
    """Export an authorized replay; supply the trusted asset cohort for detached images."""
    if split != "public" or not authorized_for_training:
        raise ValueError("sft.chat requires a replay authorized for public training")
    if task is not None and task.split != split:
        raise ValueError("training split does not match the replay task")
    mapped = deepcopy(messages)
    marked = False
    for block in _content_blocks(mapped):
        if ASSET_PNG_SHA256 in block:
            marked = True
            del block[ASSET_PNG_SHA256]
    cohort_hashes = {
        digest
        for cohort_task in asset_cohort
        if (evidence := cohort_task.asset_evidence) is not None
        for digest in evidence.pages.values()
    }
    settings = _CONFIG.validate_python({"type": "openai", **(config or {})})
    if isinstance(settings, _ChatTemplateConfig):
        _review_replay_images(_content_blocks(mapped), task, cohort_hashes, marked=marked)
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

    projected = convert_to_openai_messages(mapped)
    _review_replay_images(_content_blocks(projected), task, cohort_hashes, marked=marked)
    return {
        "messages": projected,
        "tools": [convert_to_openai_tool(schema) for schema in tools],
    }
