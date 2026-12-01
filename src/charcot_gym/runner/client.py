"""OpenAI-compatible chat-completions adapter."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from charcot_gym.runner.defaults import REQUEST_TIMEOUT, STANDARD_MAX_OUTPUT


@dataclass(frozen=True)
class ModelConfig:
    """Request settings for a chat-completions provider."""

    model: str
    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "OPENROUTER_API_KEY"
    temperature: float = 0.0
    max_tokens: int = STANDARD_MAX_OUTPUT
    timeout: float = REQUEST_TIMEOUT
    retries: int = 3
    retry_backoff_s: float = 0.5
    price_table: dict[str, dict[str, float]] = field(default_factory=dict)
    supports_images: bool = True
    tasks_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")


class ChatCompletionError(RuntimeError):
    """A sanitized provider failure safe to classify in run artifacts."""

    def __init__(self, kind: str, message: str, *, http_status: int | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.http_status = http_status


class ChatTimeoutError(TimeoutError):
    """A bounded chat-completions request or episode exceeded its deadline."""


class EpisodeDeadlineError(ChatTimeoutError):
    """The episode ran out of time locally."""


class ChatClient(Protocol):
    """Minimal interface consumed by the episode loop."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Return one parsed response, including its optional top-level provider."""


class OpenAIChatClient:
    """Synchronous adapter using bounded asynchronous HTTP requests."""

    def __init__(
        self, config: ModelConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.config = config
        self.transport = transport

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Send one bounded chat-completions request and return its JSON response."""
        api_key = os.environ.get(self.config.api_key_env)
        if not api_key:
            raise ChatCompletionError(
                "configuration_error",
                f"missing API key environment variable: {self.config.api_key_env}",
            )
        payload = {
            "model": self.config.model,
            "messages": messages,
            "tools": tools,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        episode_limited = timeout_s is not None and timeout_s <= self.config.timeout
        request_timeout = (
            min(self.config.timeout, timeout_s) if timeout_s is not None else self.config.timeout
        )
        if request_timeout <= 0:
            raise EpisodeDeadlineError("episode deadline exceeded")
        return asyncio.run(
            self._complete(payload, api_key, request_timeout, episode_limited=episode_limited)
        )

    async def _complete(
        self, payload: dict[str, Any], api_key: str, timeout_s: float, *, episode_limited: bool
    ) -> dict[str, Any]:
        timeout = httpx.Timeout(
            timeout_s,
            connect=timeout_s,
            read=timeout_s,
            write=timeout_s,
            pool=timeout_s,
        )
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        try:
            async with asyncio.timeout(timeout_s) as deadline:
                async with httpx.AsyncClient(timeout=timeout, transport=self.transport) as client:
                    for attempt in range(self.config.retries + 1):
                        try:
                            response = await client.post(
                                f"{self.config.base_url.rstrip('/')}/chat/completions",
                                json=payload,
                                headers=headers,
                            )
                            response.raise_for_status()
                            try:
                                data = response.json()
                            except ValueError as error:
                                raise ChatCompletionError(
                                    "invalid_response", "invalid chat-completions response"
                                ) from error
                            if not isinstance(data, dict):
                                raise ChatCompletionError(
                                    "invalid_response", "invalid chat-completions response"
                                )
                            return data
                        except httpx.HTTPStatusError as error:
                            status = error.response.status_code
                            retryable = status == 429 or 500 <= status < 600
                            if not retryable or attempt >= self.config.retries:
                                detail = error.response.text
                                try:
                                    body = error.response.json()
                                except ValueError:
                                    body = None
                                if isinstance(body, dict):
                                    server_error = body.get("error")
                                    server_message = (
                                        server_error.get("message")
                                        if isinstance(server_error, dict)
                                        else None
                                    )
                                    if not isinstance(server_message, str):
                                        server_message = body.get("message")
                                    if isinstance(server_message, str) and server_message:
                                        detail = server_message
                                detail = str(detail).strip()[:500]
                                raise ChatCompletionError(
                                    "http_error",
                                    f"chat-completions HTTP {status}: {detail}",
                                    http_status=status,
                                ) from error
                        except httpx.TimeoutException as error:
                            if attempt >= self.config.retries:
                                raise ChatTimeoutError(
                                    "chat-completions request timed out"
                                ) from error
                        except httpx.RequestError as error:
                            if attempt >= self.config.retries:
                                raise ChatCompletionError(
                                    "request_error", "chat-completions request failed"
                                ) from error
                        await asyncio.sleep(self.config.retry_backoff_s * (2**attempt))
        except TimeoutError as error:
            if episode_limited and deadline.expired():
                raise EpisodeDeadlineError("episode deadline exceeded") from error
            raise ChatTimeoutError("chat-completions request timed out") from error
        raise ChatCompletionError("request_error", "chat-completions request failed")
