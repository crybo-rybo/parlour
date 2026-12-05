"""Thin OpenAI-compatible HTTP LLM client (Ollama, llama.cpp, vLLM, OpenRouter, OpenAI)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


class LLMError(RuntimeError):
    """Raised when an LLM request fails or returns an unparseable payload."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] | str


@dataclass(frozen=True)
class LLMResponse:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse: ...


@dataclass(frozen=True)
class LLMConfig:
    model: str
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    disable_reasoning: bool = False
    timeout_seconds: float = 60.0
    temperature: float = 0.7
    max_tokens: int = 768

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        disable_reasoning: bool | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMConfig | None:
        resolved_model = model or os.environ.get("PARLOUR_MODEL")
        if not resolved_model:
            return None
        resolved_url = base_url or os.environ.get("PARLOUR_BASE_URL") or "http://localhost:11434/v1"
        resolved_key = api_key or os.environ.get("PARLOUR_API_KEY") or "ollama"
        if disable_reasoning is None:
            env_dr = os.environ.get("PARLOUR_DISABLE_REASONING", "").strip().lower()
            resolved_dr = env_dr in ("1", "true", "yes", "on")
        else:
            resolved_dr = disable_reasoning
        resolved_timeout = timeout_seconds or float(os.environ.get("PARLOUR_TIMEOUT", "60"))
        return cls(
            model=resolved_model,
            base_url=resolved_url.rstrip("/"),
            api_key=resolved_key,
            disable_reasoning=resolved_dr,
            timeout_seconds=resolved_timeout,
        )


class OpenAICompatClient:
    """Minimal, dependency-light client for OpenAI-compatible /chat/completions endpoints."""

    def __init__(self, config: LLMConfig, *, http_client: httpx.Client | None = None) -> None:
        self.config = config
        self._http = http_client or httpx.Client(timeout=config.timeout_seconds)

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        url = f"{self.config.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if self.config.disable_reasoning:
            payload["reasoning_effort"] = "none"

        try:
            resp = self._http.post(url, headers=headers, json=payload)
            if (
                resp.status_code == 500
                and self.config.temperature > 0.25
                and "syntax error" in resp.text.lower()
            ):
                # Some local servers (e.g. Ollama XML tool parsers) intermittently 500 on
                # higher-temperature tool-call syntax; retry once with lower temperature.
                retry_payload = dict(payload, temperature=0.2)
                resp = self._http.post(url, headers=headers, json=retry_payload)
            if resp.status_code >= 400:
                detail = resp.text.strip()[:500]
                raise LLMError(
                    f"LLM HTTP {resp.status_code} from {url}: {detail or resp.reason_phrase}"
                )
            body = resp.json()
        except LLMError:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

        return parse_openai_response(body)


def parse_openai_response(body: dict[str, Any]) -> LLMResponse:
    """Parse an OpenAI chat completion JSON payload into an LLMResponse."""
    try:
        choices = body["choices"]
        if not choices:
            raise LLMError("LLM response contained no choices.")
        message = choices[0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"Malformed LLM response structure: {exc}") from exc

    raw_content = message.get("content")
    content = raw_content if isinstance(raw_content, str) else None

    tool_calls: list[ToolCall] = []
    for idx, raw_tc in enumerate(message.get("tool_calls") or []):
        try:
            fn = raw_tc["function"]
            tc_id = str(raw_tc.get("id") or f"call_{idx}")
            name = str(fn["name"])
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, dict):
                args: dict[str, Any] | str = raw_args
            elif isinstance(raw_args, str):
                args = raw_args
            else:
                args = json.dumps(raw_args)
            tool_calls.append(ToolCall(id=tc_id, name=name, arguments=args))
        except (KeyError, TypeError) as exc:
            raise LLMError(f"Malformed tool_call entry: {exc}") from exc

    return LLMResponse(content=content, tool_calls=tool_calls)


class ScriptedLLMClient:
    """Deterministic scripted LLM client for unit tests and replay verification."""

    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self.recorded_requests: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        self.recorded_requests.append((messages, tools))
        if not self._responses:
            raise LLMError("ScriptedLLMClient ran out of scripted responses.")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
