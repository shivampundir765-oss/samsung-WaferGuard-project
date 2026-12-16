"""OpenAI and Anthropic LLMProvider implementations registered with ProviderFactory."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx
from pydantic import BaseModel

from waferguard.core.decorators import circuit_breaker
from waferguard.core.protocols import LLMProvider, LLMResult, Message, ProviderFactory, ToolSpec


@ProviderFactory.register("openai")
class OpenAIProvider(LLMProvider):
    """OpenAI Chat Completions provider via httpx."""

    @circuit_breaker(failure_threshold=3, recovery_s=30.0)
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        if not self.settings.llm_api_key:
            raise RuntimeError("WAFERGUARD_LLM_API_KEY is required for openai provider.")
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": 0.0,
        }
        headers = {"Authorization": f"Bearer {self.settings.llm_api_key}"}
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        content = str(data["choices"][0]["message"]["content"])
        parsed = response_model.model_validate_json(content) if response_model and content else None
        return LLMResult(content=content, parsed=parsed)


@ProviderFactory.register("anthropic")
class AnthropicProvider(LLMProvider):
    """Anthropic Messages provider via httpx."""

    @circuit_breaker(failure_threshold=3, recovery_s=30.0)
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        if not self.settings.llm_api_key:
            raise RuntimeError("WAFERGUARD_LLM_API_KEY is required for anthropic provider.")
        sys_msgs = [m.content for m in messages if m.role == "system"]
        user_msgs = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "max_tokens": 1024,
            "temperature": 0.0,
            "system": "\n\n".join(sys_msgs),
            "messages": user_msgs,
        }
        headers = {
            "x-api-key": self.settings.llm_api_key,
            "anthropic-version": "2023-06-01",
        }
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        content = str(data["content"][0]["text"])
        parsed = response_model.model_validate_json(content) if response_model and content else None
        return LLMResult(content=content, parsed=parsed)
