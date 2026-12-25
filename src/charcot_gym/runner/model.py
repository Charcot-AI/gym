"""Configuration for the optional LangChain model integrations."""

from __future__ import annotations

import asyncio
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from charcot_gym.runner.defaults import REQUEST_TIMEOUT

OPENROUTER_APP_TITLE = "Charcot Gym"
OPENROUTER_APP_URL = "https://github.com/Charcot-AI/gym"

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel, LanguageModelInput
    from langchain_core.messages import BaseMessage
    from langchain_core.runnables import Runnable


class ModelSpec(BaseModel):
    """Provider and model names with provider-owned constructor arguments."""

    model_config = ConfigDict(extra="allow", hide_input_in_errors=True)

    provider: Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=1)]
    model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

    @property
    def kwargs(self) -> dict[str, Any]:
        """Return the provider constructor arguments."""
        return self.model_extra or {}


class ModelConfig(BaseModel):
    """Runner settings kept separate from provider constructor arguments."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    model: ModelSpec
    native_template_parity: bool = False
    retry_attempts: int = Field(default=4, ge=1)
    price_table: dict[str, dict[str, float]] = Field(default_factory=dict)
    supports_images: bool = True
    # How the model acts on browser tasks: by element with the page as text, or by pixel with
    # screenshots.
    browser_actions: Literal["typed", "pixel"] = "typed"
    tasks_dir: Path | None = None
    confidence: bool = Field(
        default=False, description="Offer the submit tool an optional confidence report."
    )


class EpisodeDeadlineError(TimeoutError):
    """The episode exhausted its wall-clock budget."""


def _openrouter_max_output(spec: ModelSpec) -> dict[str, Any] | None:
    if not re.fullmatch(r"[\w~-][\w.~-]*/[\w~-][\w.~:-]*", spec.model):
        return None
    response = httpx.get(
        f"https://openrouter.ai/api/v1/models/{spec.model}/endpoints", timeout=REQUEST_TIMEOUT
    )
    response.raise_for_status()
    endpoints = response.json()["data"]["endpoints"]
    extra = spec.kwargs.get("model_kwargs") or {}
    routing = spec.kwargs.get("openrouter_provider", extra.get("provider")) or {}
    only = routing.get("only") or []
    order = routing.get("order") or []
    required_order = [] if routing.get("allow_fallbacks", True) else order
    requested_tier = spec.kwargs.get("service_tier", extra.get("service_tier"))
    if not requested_tier and not order:
        requested_tier = {"nitro": "priority", "floor": "flex"}.get(spec.model.rpartition(":")[2])
    tiers = {"priority" if requested_tier == "fast" else requested_tier}
    if requested_tier == "ultrafast" and routing.get("allow_fallbacks", True):
        tiers.add("priority")
    candidates: list[tuple[int, str]] = []
    for endpoint in endpoints:
        tag = endpoint.get("tag") or ""
        slugs = {tag}
        prefix, _, suffix = tag.rpartition("/")
        if suffix in {"fast", "priority"}:
            slugs.update({f"{prefix}/fast", f"{prefix}/priority"})
        providers = slugs | {endpoint.get("provider_name")}
        while prefix:
            providers.add(prefix)
            prefix = prefix.rpartition("/")[0]
        if any(group and providers.isdisjoint(group) for group in (only, required_order)):
            continue
        if not providers.isdisjoint(routing.get("ignore") or []):
            continue
        if endpoint.get("status", 0) != 0:
            continue
        tier = endpoint.get("service_tier")
        if tier and tier not in tiers and slugs.isdisjoint(only) and slugs.isdisjoint(order):
            continue
        params = endpoint.get("supported_parameters") or []
        keys = {"max_tokens", "max_completion_tokens"}.intersection(params)
        limit = endpoint.get("max_completion_tokens")
        if "tools" in params and keys and type(limit) is int and limit > 0:
            candidates.extend((limit, key) for key in keys)
    if not candidates:
        return None
    # OpenRouter filters by response length. Naming routes ourselves can opt into paid tiers.
    maximum, parameter = max(candidates, key=lambda item: (item[0], item[1] == "max_tokens"))
    return {parameter: maximum}


def _model_max_output(config: ModelConfig) -> dict[str, Any]:
    spec = config.model
    error = f"Cannot determine maximum output tokens for {spec.model}; set --max-tokens."
    base_env = {
        "openrouter": ("OPENROUTER_API_BASE",),
        "openai": ("OPENAI_API_BASE", "OPENAI_BASE_URL"),
    }
    if (
        spec.kwargs.get("base_url")
        or spec.kwargs.get(f"{spec.provider}_api_base")
        or any(os.environ.get(key) for key in base_env.get(spec.provider, ()))
    ):
        raise ValueError(error)
    if spec.provider == "openrouter":
        try:
            output = _openrouter_max_output(spec)
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(error) from exc
        if output is None:
            raise ValueError(error)
        return output
    limit = (load_model(config).profile or {}).get("max_output_tokens")
    if type(limit) is not int or limit <= 0:
        raise ValueError(error)
    return {"max_tokens": limit}


def with_max_output(config: ModelConfig, override: int | None = None) -> ModelConfig:
    """Resolve the maximum before launching episodes, without changing caller settings."""
    spec = config.model
    kwargs = dict(spec.kwargs)
    parameter = "max_tokens"
    limit = kwargs.pop("max_tokens", None)
    if spec.provider in {"openai", "openrouter"}:
        completion = kwargs.pop("max_completion_tokens", None)
        if completion is not None:
            limit = completion
            if spec.provider == "openrouter":
                parameter = "max_completion_tokens"
    if override is not None:
        limit = override
    if limit is None:
        kwargs.update(_model_max_output(config))
    else:
        if type(limit) is not int or limit <= 0:
            raise ValueError("max_tokens must be a positive integer")
        kwargs[parameter] = limit
    model = ModelSpec(provider=spec.provider, model=spec.model, **kwargs)
    return config.model_copy(update={"model": model})


def validate_native_template(config: ModelConfig) -> None:
    """Require offline adapter evidence for native-template parity claims."""
    if not config.native_template_parity:
        return
    if config.model.provider == "openai" and (
        config.model.kwargs.get("base_url") or config.model.kwargs.get("openai_api_base")
    ):
        raise ValueError(
            "ChatOpenAI with a vLLM endpoint drops native reasoning from Chat Completions"
        )
    from charcot_gym.runner._native_templates import require_parity_evidence  # noqa: PLC0415

    require_parity_evidence(config.model.provider, config.model.model)


def load_model(config: ModelConfig) -> BaseChatModel:
    """Construct and validate a model before scheduling any episodes."""
    validate_native_template(config)
    from langchain.chat_models import init_chat_model  # noqa: PLC0415

    kwargs = dict(config.model.kwargs)
    if {"model_provider", "configurable_fields", "config_prefix"} & kwargs.keys():
        raise ValueError("model arguments may not override LangChain provider selection")
    if config.model.provider == "openrouter":
        kwargs.setdefault("app_title", os.environ.get("OPENROUTER_APP_TITLE", OPENROUTER_APP_TITLE))
        kwargs.setdefault("app_url", os.environ.get("OPENROUTER_APP_URL", OPENROUTER_APP_URL))
    provider_retries_off = 1 if config.model.provider == "google_genai" else 0
    if kwargs.pop("max_retries", provider_retries_off) != provider_retries_off:
        raise ValueError("provider retries must be disabled; use retry_attempts instead")
    if "retries" in kwargs:
        raise ValueError("provider retries must be disabled; use retry_attempts instead")
    model = init_chat_model(
        config.model.model,
        model_provider=config.model.provider,
        max_retries=provider_retries_off,
        **kwargs,
    )
    return cast("BaseChatModel", model)


def bind_model(
    model: BaseChatModel,
    schemas: list[dict[str, Any]],
    config: ModelConfig,
    *,
    deadline: float | None = None,
) -> Runnable[LanguageModelInput, BaseMessage]:
    """Bind schemas and retry only the model request."""
    from httpx import TransportError  # noqa: PLC0415
    from langchain_core.runnables import RunnableLambda  # noqa: PLC0415
    from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: PLC0415
    from openai import APIConnectionError, InternalServerError, RateLimitError  # noqa: PLC0415
    from openrouter.errors import (  # noqa: PLC0415
        BadGatewayResponseError,
        InternalServerResponseError,
        ProviderOverloadedResponseError,
        RequestTimeoutResponseError,
        ServiceUnavailableResponseError,
        TooManyRequestsResponseError,
    )

    kwargs = {"retries": None} if config.model.provider == "openrouter" else {}
    bound = model.bind_tools([convert_to_openai_tool(schema) for schema in schemas], **kwargs)

    async def invoke_before_deadline(messages: LanguageModelInput) -> BaseMessage:
        if deadline is None:
            return await bound.ainvoke(messages)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise EpisodeDeadlineError("episode deadline exceeded")
        return await bound.ainvoke(messages, **_request_timeout(config.model, remaining))

    return (bound if deadline is None else RunnableLambda(invoke_before_deadline)).with_retry(
        retry_if_exception_type=(
            TransportError,
            APIConnectionError,
            InternalServerError,
            RateLimitError,
            BadGatewayResponseError,
            InternalServerResponseError,
            ProviderOverloadedResponseError,
            RequestTimeoutResponseError,
            ServiceUnavailableResponseError,
            TooManyRequestsResponseError,
        ),
        stop_after_attempt=config.retry_attempts,
    )


async def invoke_with_deadline(
    model: Runnable[LanguageModelInput, BaseMessage],
    messages: LanguageModelInput,
    deadline: float,
) -> BaseMessage:
    """Cancel the model invocation, including retries, when the episode budget expires."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise EpisodeDeadlineError("episode deadline exceeded")
    try:
        async with asyncio.timeout(remaining) as budget:
            return await model.ainvoke(messages)
    except TimeoutError as exc:
        if budget.expired():
            raise EpisodeDeadlineError("episode deadline exceeded") from exc
        raise


def _request_timeout(spec: ModelSpec, remaining: float) -> dict[str, Any]:
    """Cap supported provider request timeouts at the remaining episode budget."""
    timeout = spec.kwargs.get("timeout")
    if spec.provider == "openai":
        return {
            "timeout": min(timeout, remaining) if isinstance(timeout, (int, float)) else remaining
        }
    if spec.provider == "openrouter":
        timeout = spec.kwargs.get("request_timeout", timeout)
        remaining_ms = max(1, int(remaining * 1000))
        return {
            "timeout_ms": min(timeout, remaining_ms) if isinstance(timeout, int) else remaining_ms
        }
    return {}
