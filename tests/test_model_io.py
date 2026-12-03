from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from openrouter import OpenRouter

from charcot_gym.runner.model import ModelConfig, ModelSpec, bind_model, load_model

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "native_chat_templates.json").read_text()
)


def config_for(provider: str, model: str = "synthetic", **kwargs: Any) -> ModelConfig:
    return ModelConfig(
        model=ModelSpec(provider=provider, model=model, api_key="synthetic-key", **kwargs),
        retry_attempts=1,
    )


def completion(model: str) -> dict[str, Any]:
    assistant = deepcopy(FIXTURE["assistant"])
    assistant["reasoning"] = assistant.pop("reasoning_content")
    for call in assistant["tool_calls"]:
        call["function"]["arguments"] = json.dumps(call["function"]["arguments"])
    return {
        "id": "synthetic",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "system_fingerprint": None,
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": assistant}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5, "cost": 0.01},
    }


def test_core_import_does_not_load_model_dependencies() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import charcot_gym, charcot_gym.runner, charcot_gym.formats; "
            "assert not any(m.startswith(('langchain', 'transformers')) for m in sys.modules)",
        ],
        check=True,
        capture_output=True,
    )


def test_unknown_provider_fails_at_load() -> None:
    with pytest.raises(ValueError, match="Unsupported provider"):
        load_model(config_for("unknown"))


@pytest.mark.parametrize("provider", ["openai", "openrouter"])
def test_missing_native_serving_evidence_fails_at_load(provider: str) -> None:
    config = config_for(provider, FIXTURE["models"][0]["model"])
    config.native_template_parity = True
    with pytest.raises(ValueError, match="native"):
        load_model(config)


@pytest.mark.parametrize("reference", FIXTURE["models"], ids=lambda ref: ref["model"])
def test_openrouter_round_trips_reference_conversation(reference: dict[str, str]) -> None:
    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=completion(reference["model"]))

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        sdk = OpenRouter(api_key="synthetic-key", client=http, server_url="https://example.invalid")
        config = config_for("openrouter", reference["model"], client=sdk)
        bound = bind_model(load_model(config), FIXTURE["tools"], config)
        user = HumanMessage(content=FIXTURE["user"]["content"])
        reply = bound.invoke([user])
        tool_result = ToolMessage(
            content=FIXTURE["tool_result"]["content"],
            tool_call_id=FIXTURE["tool_result"]["tool_call_id"],
        )
        bound.invoke([user, reply, tool_result])
    expected = FIXTURE["assistant"]
    assert reply.content == expected["content"]
    assert [b["reasoning"] for b in reply.content_blocks if b["type"] == "reasoning"] == [
        expected["reasoning_content"]
    ]
    assert reply.tool_calls == [
        {
            "id": call["id"],
            "name": call["function"]["name"],
            "args": call["function"]["arguments"],
            "type": "tool_call",
        }
        for call in expected["tool_calls"]
    ]
    assert reply.response_metadata["cost"] == 0.01
    assert requests[0]["tools"] == FIXTURE["tools"]
    sent_assistant = requests[1]["messages"][1]
    sent_tool = requests[1]["messages"][2]
    assert sent_assistant == completion(reference["model"])["choices"][0]["message"]
    assert sent_tool == {
        "role": "tool",
        "tool_call_id": tool_result.tool_call_id,
        "content": tool_result.content,
    }
    assert requests[0]["messages"][0]["content"] in reference["native_prompt"]
    assert sent_assistant["reasoning"] in reference["native_round_trip"]
    assert sent_assistant["content"] in reference["native_round_trip"]
    assert "found" in reference["native_round_trip"]


@pytest.mark.parametrize("provider", ["openai", "openrouter"])
def test_provider_uses_one_transport_request_per_langchain_attempt(provider: str) -> None:
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(500, json={"error": {"message": "temporary", "code": 500}})
        return httpx.Response(200, json=completion("synthetic"))

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        if provider == "openrouter":
            sdk = OpenRouter(
                api_key="synthetic-key", client=http, server_url="https://example.invalid"
            )
            config = config_for(provider, client=sdk)
        else:
            config = config_for(provider, http_client=http, base_url="https://example.invalid")
        model = load_model(config)
        with pytest.raises(Exception, match="temporary"):
            bind_model(model, FIXTURE["tools"], config).invoke(
                [HumanMessage(content="Look up S1.")]
            )
        assert calls == 1
        assert (
            bind_model(model, FIXTURE["tools"], config)
            .invoke([HumanMessage(content="Look up S1.")])
            .tool_calls
        )
        assert calls == 2
