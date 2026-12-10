"""OpenAI-compatible chat completions client with retries and backoff.

Works with OpenAI and any server that speaks the same API (Azure OpenAI proxy, vLLM, Ollama).
"""

from __future__ import annotations

import asyncio
import logging
import random

import httpx

from agent_router.llm.base import LLMError, Message

logger = logging.getLogger(__name__)

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class OpenAIClient:
    name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_s: float = 20.0,
        max_retries: int = 2,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.max_retries = max_retries
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    async def complete(
        self, messages: list[Message], *, temperature: float = 0.0, json_mode: bool = False
    ) -> str:
        body: dict[str, object] = {
            "model": self.model,
            "messages": [m.model_dump() for m in messages],
            "temperature": temperature,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.post("/chat/completions", json=body)
                if resp.status_code in RETRY_STATUS:
                    raise httpx.HTTPStatusError(
                        f"retryable status {resp.status_code}", request=resp.request, response=resp
                    )
                resp.raise_for_status()
                data = resp.json()
                return str(data["choices"][0]["message"]["content"] or "")
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_error = exc
                retryable = not isinstance(exc, httpx.HTTPStatusError) or (
                    exc.response.status_code in RETRY_STATUS
                )
                if not retryable or attempt == self.max_retries:
                    break
                delay = min(8.0, 0.5 * 2**attempt) + random.uniform(0, 0.25)
                logger.warning(
                    "llm call failed, retrying", extra={"attempt": attempt + 1, "delay_s": delay}
                )
                await asyncio.sleep(delay)
            except (KeyError, IndexError, ValueError) as exc:
                raise LLMError(f"unexpected LLM response: {exc}") from exc
        raise LLMError(f"LLM call failed: {last_error}") from last_error

    async def aclose(self) -> None:
        await self._client.aclose()
