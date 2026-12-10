"""Offline LLM clients for local dev and tests.

FakeLLM returns empty replies, so every agent falls back to its rule-based path.
That keeps the service fully usable with no API key.
"""

from __future__ import annotations

from collections.abc import Callable

from agent_router.llm.base import LLMError, Message


class FakeLLM:
    name = "fake"

    async def complete(
        self, messages: list[Message], *, temperature: float = 0.0, json_mode: bool = False
    ) -> str:
        return ""

    async def aclose(self) -> None:
        return None


class ScriptedLLM:
    """Returns replies from a function. Handy for testing the LLM code paths."""

    name = "scripted"

    def __init__(self, responder: Callable[[list[Message], bool], str]) -> None:
        self._responder = responder
        self.calls: list[tuple[list[Message], bool]] = []

    async def complete(
        self, messages: list[Message], *, temperature: float = 0.0, json_mode: bool = False
    ) -> str:
        self.calls.append((messages, json_mode))
        reply = self._responder(messages, json_mode)
        if reply == "__raise__":
            raise LLMError("scripted failure")
        return reply

    async def aclose(self) -> None:
        return None
