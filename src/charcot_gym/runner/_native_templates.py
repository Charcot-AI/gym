"""Offline native-template evidence for the supported model adapters."""

import json
from copy import deepcopy
from functools import cache
from importlib.resources import files
from typing import Any

from charcot_gym.runner.model import ModelConfig, bind_model, load_model


def read_fixtures() -> dict[str, Any]:
    fixture: dict[str, Any] = json.loads(
        files("charcot_gym.runner")
        .joinpath("native_chat_templates.json")
        .read_text(encoding="utf-8")
    )
    return fixture


def openrouter_completion(model: str, assistant: dict[str, Any]) -> dict[str, Any]:
    message = deepcopy(assistant)
    message["reasoning"] = message.pop("reasoning_content")
    for call in message["tool_calls"]:
        call["function"]["arguments"] = json.dumps(call["function"]["arguments"])
    return {
        "id": "synthetic",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "system_fingerprint": None,
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5, "cost": 0.01},
    }


@cache
def require_parity_evidence(provider: str, model: str) -> None:
    fixture = read_fixtures()
    evidence = {
        (ref["provider"], ref["model"]): ref for ref in fixture["models"] if "provider" in ref
    }
    reference = evidence.get((provider, model))
    if provider != "openrouter" or reference is None:
        raise ValueError(f"No recorded native template evidence for {provider}/{model}")
    if not _openrouter_round_trip(model, fixture, reference):
        raise ValueError(f"Native template fixture round-trip failed for {provider}/{model}")


def _openrouter_round_trip(model: str, fixture: dict[str, Any], reference: dict[str, str]) -> bool:
    import httpx  # noqa: PLC0415
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: PLC0415
    from langsmith import tracing_context  # noqa: PLC0415
    from openrouter import OpenRouter  # noqa: PLC0415

    requests: list[dict[str, Any]] = []
    expected = fixture["assistant"]
    completion = openrouter_completion(model, expected)

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=completion)

    with (
        tracing_context(enabled=False),
        httpx.Client(transport=httpx.MockTransport(respond), trust_env=False) as http,
    ):
        sdk = OpenRouter(api_key="synthetic-key", client=http, server_url="https://example.invalid")
        config = ModelConfig.model_validate(
            {
                "model": {
                    "provider": "openrouter",
                    "model": model,
                    "client": sdk,
                    "cache": False,
                    "api_key": "synthetic-key",
                },
                "retry_attempts": 1,
            }
        )
        bound = bind_model(load_model(config), fixture["tools"], config)
        user = HumanMessage(content=fixture["user"]["content"])
        reply = bound.invoke([user])
        if not isinstance(reply, AIMessage):
            return False
        tool = fixture["tool_result"]
        bound.invoke(
            [user, reply, ToolMessage(content=tool["content"], tool_call_id=tool["tool_call_id"])]
        )

    calls = [
        {
            "id": call["id"],
            "name": call["function"]["name"],
            "args": call["function"]["arguments"],
            "type": "tool_call",
        }
        for call in expected["tool_calls"]
    ]
    rendered = reference["native_round_trip"].partition(fixture["user"]["content"])[2]
    return (
        len(requests) == 2
        and requests[0]["tools"] == fixture["tools"]
        and requests[0]["messages"] == [fixture["user"]]
        and requests[1]["messages"]
        == [
            fixture["user"],
            completion["choices"][0]["message"],
            {key: tool[key] for key in ("role", "content", "tool_call_id")},
        ]
        and reply.content == expected["content"]
        and [
            block.get("reasoning") for block in reply.content_blocks if block["type"] == "reasoning"
        ]
        == [expected["reasoning_content"]]
        and reply.tool_calls == calls
        and fixture["user"]["content"] in reference["native_prompt"]
        and expected["reasoning_content"] in rendered
        and expected["content"] in rendered
        and reference["native_tool_call"] in rendered
        and tool["content"] in rendered
    )
