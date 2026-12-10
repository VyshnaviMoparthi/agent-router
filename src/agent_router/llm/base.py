"""LLM client interface."""

from __future__ import annotations

import json
import re
from typing import Any, Literal, Protocol

from pydantic import BaseModel


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMError(RuntimeError):
    """Raised when the LLM call fails after retries."""


class LLMClient(Protocol):
    name: str

    async def complete(
        self, messages: list[Message], *, temperature: float = 0.0, json_mode: bool = False
    ) -> str: ...

    async def aclose(self) -> None: ...


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Pull the first JSON object out of an LLM reply. Returns None if there isn't one."""
    if not text:
        return None
    match = _JSON_BLOCK.search(text)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None
