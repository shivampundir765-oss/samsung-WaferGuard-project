"""Local Ollama LLMProvider implementation with circuit breaker."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx
from pydantic import BaseModel

from waferguard.core.decorators import circuit_breaker
from waferguard.core.protocols import LLMProvider, LLMResult, Message, ProviderFactory, ToolSpec


@ProviderFactory.register("local")
class OllamaProvider(LLMProvider):
    """Ollama /api/chat provider for offline local inference."""

    @circuit_breaker(failure_threshold=3, recovery_s=30.0)
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {"temperature": 0.0},
        }
        if response_model is not None:
            payload["format"] = response_model.model_json_schema()

        url = f"{self.settings.llm_base_url.rstrip('/')}/api/chat"
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        content = str(data.get("message", {}).get("content", ""))
        parsed = response_model.model_validate_json(content) if response_model and content else None
        return LLMResult(content=content, parsed=parsed)
