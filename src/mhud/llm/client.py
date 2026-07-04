from __future__ import annotations

from typing import Any

import httpx


class OpenAICompatibleLLM:
    """Small async client for vLLM's OpenAI-compatible chat endpoint."""

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", timeout: float = 600.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    async def complete(
        self,
        *,
        system: str,
        content: list[dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            response.raise_for_status()
            body = response.json()
        result = body.get("choices", [{}])[0].get("message", {}).get("content", "")
        if isinstance(result, list):
            result = "\n".join(
                str(part.get("text", part)) if isinstance(part, dict) else str(part)
                for part in result
            )
        return self._strip_thinking(str(result))

    async def ready(self) -> bool:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/models", headers=headers)
            return response.is_success
        except Exception:
            return False

    @staticmethod
    def _strip_thinking(text: str) -> str:
        import re

        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
