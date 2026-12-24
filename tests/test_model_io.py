from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import httpx
import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from openrouter import OpenRouter

from charcot_gym.runner import _native_templates
from charcot_gym.runner.model import ModelConfig, ModelSpec, bind_model, load_model, with_max_output

FIXTURE = _native_templates.read_fixtures()


def config_for(provider: str, model: str = "synthetic", **kwargs: Any) -> ModelConfig:
    return ModelConfig(
        model=ModelSpec(provider=provider, model=model, api_key="synthetic-key", **kwargs),
        retry_attempts=1,
    )


def completion(model: str) -> dict[str, Any]:
    return _native_templates.openrouter_completion(model, FIXTURE["assistant"])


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


def test_openrouter_attribution_identifies_gym(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_APP_TITLE", raising=False)
    monkeypatch.delenv("OPENROUTER_APP_URL", raising=False)

    model = load_model(config_for("openrouter"))

    assert model.app_title == "Charcot Gym"
    assert model.app_url == "https://github.com/Charcot-AI/gym"


def test_openrouter_attribution_uses_environment_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_APP_TITLE", "Env Eval")
    monkeypatch.setenv("OPENROUTER_APP_URL", "https://env.example.com")

    model = load_model(config_for("openrouter"))

    assert model.app_title == "Env Eval"
    assert model.app_url == "https://env.example.com"


def test_openrouter_attribution_can_be_overridden() -> None:
    model = load_model(
        config_for("openrouter", app_title="Custom Eval", app_url="https://example.com")
    )

    assert model.app_title == "Custom Eval"
    assert model.app_url == "https://example.com"


@pytest.mark.parametrize(
    "reference",
    [ref for ref in FIXTURE["models"] if "provider" in ref],
    ids=lambda ref: ref["model"],
)
def test_passing_native_fixture_is_accepted_at_load(
    reference: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbid_network(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        pytest.fail("The parity gate must use the offline transport")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbid_network)
    config = config_for(reference["provider"], reference["model"])
    config.native_template_parity = True
    assert load_model(config).model == reference["model"]


@pytest.mark.parametrize("base_url_key", ["base_url", "openai_api_base"])
def test_vllm_native_parity_is_rejected_at_load(base_url_key: str) -> None:
    config = config_for(
        "openai", FIXTURE["models"][0]["model"], **{base_url_key: "https://example.invalid"}
    )
    config.native_template_parity = True
    with pytest.raises(ValueError, match="vLLM endpoint drops native reasoning"):
        load_model(config)


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openrouter", "unknown"),
        ("openrouter", "Qwen/Qwen3.5-35B-A3B"),
        ("openrouter", "google/medgemma-2-26b-a4b-it"),
        ("anthropic", FIXTURE["models"][0]["model"]),
    ],
)
def test_missing_native_template_evidence_fails_at_load(provider: str, model: str) -> None:
    config = config_for(provider, model)
    config.native_template_parity = True
    with pytest.raises(ValueError, match="No recorded native template evidence"):
        load_model(config)


def test_fixture_that_loses_reasoning_fails_at_load(monkeypatch: pytest.MonkeyPatch) -> None:
    original = _native_templates.openrouter_completion

    def without_reasoning(model: str, assistant: dict[str, Any]) -> dict[str, Any]:
        response = original(model, assistant)
        del response["choices"][0]["message"]["reasoning"]
        return response

    monkeypatch.setattr(_native_templates, "openrouter_completion", without_reasoning)
    monkeypatch.setattr(
        _native_templates,
        "require_parity_evidence",
        _native_templates.require_parity_evidence.__wrapped__,
    )
    config = config_for("openrouter", FIXTURE["models"][0]["model"])
    config.native_template_parity = True
    with pytest.raises(ValueError, match="Native template fixture round-trip failed"):
        load_model(config)


@pytest.mark.parametrize("reference", FIXTURE["models"], ids=lambda ref: ref["hf_model"])
def test_openrouter_round_trips_reference_conversation(reference: dict[str, str]) -> None:
    requests: list[dict[str, Any]] = []
    model = reference.get("model", reference["hf_model"])

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=completion(model))

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        sdk = OpenRouter(api_key="synthetic-key", client=http, server_url="https://example.invalid")
        config = config_for("openrouter", model, client=sdk)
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
    assert sent_assistant == completion(model)["choices"][0]["message"]
    assert sent_tool == {
        "role": "tool",
        "tool_call_id": tool_result.tool_call_id,
        "content": tool_result.content,
    }
    assert requests[0]["messages"][0]["content"] in reference["native_prompt"]
    assert sent_assistant["reasoning"] in reference["native_round_trip"]
    assert sent_assistant["content"] in reference["native_round_trip"]
    assert "found" in reference["native_round_trip"]


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({}, {"max_tokens": 262144}),
        (
            {"openrouter_provider": {"only": ["large/fast"]}},
            {"max_tokens": 524288, "provider": {"only": ["large/fast"]}},
        ),
        (
            {"openrouter_provider": {"only": ["small", "alternate"], "sort": "price"}},
            {
                "max_completion_tokens": 262144,
                "provider": {"only": ["small", "alternate"], "sort": "price"},
            },
        ),
        ({"max_tokens": 4096}, {"max_tokens": 4096}),
        (
            {"openrouter_provider": {"only": ["small"]}},
            {"max_completion_tokens": 32768, "provider": {"only": ["small"]}},
        ),
        (
            {"base_url": "https://example.invalid", "max_completion_tokens": 8192},
            {"max_completion_tokens": 8192},
        ),
    ],
)
def test_openrouter_sends_maximum_or_override(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any], expected: dict[str, Any]
) -> None:
    requests = []

    def endpoints(url: str, **kwargs: Any) -> httpx.Response:
        assert {"max_tokens", "max_completion_tokens"}.isdisjoint(settings)
        assert url == "https://openrouter.ai/api/v1/models/lab/synthetic/endpoints"
        rows = [
            {
                "tag": "small/a",
                "supported_parameters": ["tools", "max_completion_tokens"],
                "max_completion_tokens": 32768,
            },
            {
                "tag": "large",
                "supported_parameters": ["tools", "max_tokens"],
                "context_length": 1048576,
                "max_completion_tokens": 262144,
            },
            {
                "tag": "large/fast",
                "service_tier": "priority",
                "supported_parameters": ["tools", "max_tokens"],
                "max_completion_tokens": 524288,
            },
            {
                "tag": "large/slow",
                "supported_parameters": ["tools", "max_tokens"],
                "max_completion_tokens": 65536,
            },
            {
                "tag": "alternate",
                "supported_parameters": ["tools", "max_completion_tokens"],
                "max_completion_tokens": 262144,
            },
            {"tag": "offline", "status": -1, "max_completion_tokens": 524288},
            {
                "tag": "no-tools",
                "supported_parameters": ["max_tokens"],
                "max_completion_tokens": 524288,
            },
        ]
        return httpx.Response(
            200, request=httpx.Request("GET", url), json={"data": {"endpoints": rows}}
        )

    monkeypatch.setattr(httpx, "get", endpoints)

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=completion("lab/synthetic"))

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        sdk = OpenRouter(api_key="synthetic-key", client=http, server_url="https://example.invalid")
        config = with_max_output(config_for("openrouter", "lab/synthetic", client=sdk, **settings))
        bound = bind_model(load_model(config), FIXTURE["tools"], config)
        bound.invoke([HumanMessage(content="Look up S1.")])

    (payload,) = requests
    keys = {"max_tokens", "max_completion_tokens", "provider"}
    assert {key: payload[key] for key in keys & payload.keys()} == expected


@pytest.mark.parametrize(
    ("variant", "settings", "maximum"),
    [
        ("nitro", {"openrouter_provider": {"only": ["host"]}}, 131072),
        ("floor", {"openrouter_provider": {"only": ["host"]}}, 65536),
        ("nitro", {"openrouter_provider": {"order": ["host"]}}, 32768),
        ("floor", {"service_tier": "default"}, 32768),
        ("nitro", {"model_kwargs": {"service_tier": "default"}}, 32768),
        ("floor", {"openrouter_provider": {"order": ["host/fast"]}}, 131072),
        ("nitro", {"openrouter_provider": {"only": ["other/fp8"]}}, 235929),
        ("floor", {"openrouter_provider": {"only": ["other/fp8"]}}, 196608),
        ("nitro", {"service_tier": "ultrafast", "openrouter_provider": {"only": ["host"]}}, 131072),
    ],
)
def test_openrouter_variant_uses_the_requested_tier(
    monkeypatch: pytest.MonkeyPatch, variant: str, settings: dict[str, Any], maximum: int
) -> None:
    model = f"lab/synthetic:{variant}"
    rows = [
        {
            "tag": f"host/{tier}",
            "service_tier": tier,
            "max_completion_tokens": limit,
            "supported_parameters": ["tools", "max_tokens"],
        }
        for tier, limit in [("priority", 131072), ("flex", 65536)]
    ]
    rows.extend(
        {
            "tag": f"other/fp8/region/{tier}",
            "service_tier": tier,
            "max_completion_tokens": limit,
            "supported_parameters": ["tools", "max_tokens"],
        }
        for tier, limit in [("priority", 235929), ("flex", 196608)]
    )
    rows.append(
        {
            "tag": "host",
            "max_completion_tokens": 32768,
            "supported_parameters": ["tools", "max_tokens"],
        }
    )

    def endpoints(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(
            200, request=httpx.Request("GET", url), json={"data": {"endpoints": rows}}
        )

    monkeypatch.setattr(httpx, "get", endpoints)
    config = config_for("openrouter", model, **settings)
    assert with_max_output(config).model.kwargs["max_tokens"] == maximum


@pytest.mark.parametrize("status", [200, 503])
def test_no_silent_default_when_maximum_is_unknown(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    def endpoints(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(
            status,
            request=httpx.Request("GET", url),
            json={"data": {"endpoints": [{"context_length": 1048576}]}},
        )

    monkeypatch.setattr(httpx, "get", endpoints)
    with pytest.raises(ValueError, match="--max-tokens"):
        with_max_output(config_for("openrouter", "lab/synthetic"))


@pytest.mark.parametrize(
    ("provider", "variable"),
    [
        ("openrouter", "OPENROUTER_API_BASE"),
        ("openai", "OPENAI_BASE_URL"),
        ("openai", "OPENAI_API_BASE"),
        ("openrouter", "openrouter_api_base"),
        ("openai", "openai_api_base"),
    ],
)
def test_custom_endpoint_never_uses_public_limits(
    monkeypatch: pytest.MonkeyPatch, provider: str, variable: str
) -> None:
    url = "https://example.invalid"
    options = {}
    if variable.isupper():
        monkeypatch.setenv(variable, url)
    else:
        options[variable] = url
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: pytest.fail("public catalog lookup"))
    config = config_for(provider, "lab/synthetic", profile={"max_output_tokens": 98765}, **options)
    with pytest.raises(ValueError, match="--max-tokens"):
        with_max_output(config)
    assert with_max_output(config, 4096).model.kwargs["max_tokens"] == 4096


def test_other_providers_use_the_model_profile() -> None:
    config = config_for("openai", profile={"max_output_tokens": 98765})
    assert with_max_output(config).model.kwargs["max_tokens"] == 98765
    assert "max_tokens" not in config.model.kwargs
    with pytest.raises(ValueError, match="--max-tokens"):
        with_max_output(config_for("openai", base_url="https://example.invalid"))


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
