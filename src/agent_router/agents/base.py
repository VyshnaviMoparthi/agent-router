"""Base agent: plan tool calls -> run tools -> write the answer.

Each step tries the LLM first and falls back to deterministic rules if the LLM is
off, fails, or returns something invalid. So the service degrades gracefully instead
of failing the request.
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from agent_router.llm.base import LLMClient, LLMError, Message, parse_json_object
from agent_router.tools.base import ToolRegistry, ToolResult

logger = logging.getLogger(__name__)

MAX_TOOL_CALLS = 3

SKU_RE = re.compile(r"\bSKU-?(\d{3,6})\b", re.IGNORECASE)
PO_RE = re.compile(r"\bPO-?(\d{3,6})\b", re.IGNORECASE)
WAREHOUSE_RE = re.compile(r"\b([A-Z]{3}-\d{2})\b", re.IGNORECASE)


def find_skus(text: str) -> list[str]:
    return list(dict.fromkeys(f"SKU-{m}" for m in SKU_RE.findall(text)))


def find_orders(text: str) -> list[str]:
    return list(dict.fromkeys(f"PO-{m}" for m in PO_RE.findall(text)))


class ToolCall(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class Plan(BaseModel):
    calls: list[ToolCall] = Field(default_factory=list, max_length=MAX_TOOL_CALLS)


class AgentResult(BaseModel):
    agent: str
    answer: str
    tool_results: list[ToolResult]
    planned_by: str  # "llm" | "rules"
    answered_by: str  # "llm" | "template"


class BaseAgent(ABC):
    name: str
    description: str
    keywords: tuple[str, ...] = ()
    tool_names: tuple[str, ...] = ()

    def __init__(self, llm: LLMClient, registry: ToolRegistry, *, tool_timeout_s: float) -> None:
        self.llm = llm
        self.tools = registry.subset(list(self.tool_names))
        self.tool_timeout_s = tool_timeout_s

    # ----- public -----
    async def run(self, query: str, history: list[Message]) -> AgentResult:
        calls, planned_by = await self._plan(query, history)
        results: list[ToolResult] = []
        tool_map = {t.name: t for t in self.tools}
        for call in calls:
            results.append(await tool_map[call.tool].run(call.args, timeout_s=self.tool_timeout_s))
        answer, answered_by = await self._answer(query, history, results)
        return AgentResult(
            agent=self.name,
            answer=answer,
            tool_results=results,
            planned_by=planned_by,
            answered_by=answered_by,
        )

    # ----- to implement -----
    @abstractmethod
    def fallback_plan(self, query: str) -> list[ToolCall]:
        """Rule-based plan used when the LLM can't plan."""

    @abstractmethod
    def format_answer(self, query: str, results: list[ToolResult]) -> str:
        """Template answer used when the LLM can't write one."""

    # ----- internals -----
    async def _plan(self, query: str, history: list[Message]) -> tuple[list[ToolCall], str]:
        tool_specs = json.dumps([t.schema() for t in self.tools])
        system = (
            f"You are the planning step of the '{self.name}' agent. {self.description}\n"
            f"Available tools (JSON schema): {tool_specs}\n"
            f'Reply with JSON only: {{"calls": [{{"tool": "<name>", "args": {{...}}}}]}}. '
            f"Use at most {MAX_TOOL_CALLS} calls. Use an empty list if no tool is needed."
        )
        messages = [Message(role="system", content=system), *history[-4:]]
        messages.append(Message(role="user", content=query))
        try:
            raw = await self.llm.complete(messages, json_mode=True)
            data = parse_json_object(raw)
            if data is not None:
                plan = Plan.model_validate(data)
                allowed = {t.name for t in self.tools}
                if all(c.tool in allowed for c in plan.calls) and (
                    plan.calls or not self.fallback_plan(query)
                ):
                    return plan.calls, "llm"
                logger.info("llm plan rejected", extra={"agent": self.name})
        except (LLMError, ValidationError) as exc:
            logger.warning("llm planning failed", extra={"agent": self.name, "error": str(exc)})
        return self.fallback_plan(query)[:MAX_TOOL_CALLS], "rules"

    async def _answer(
        self, query: str, history: list[Message], results: list[ToolResult]
    ) -> tuple[str, str]:
        system = (
            f"You are the '{self.name}' agent. {self.description}\n"
            "Answer the user using ONLY the tool results below. Be short and specific. "
            "If a tool failed, say what is missing. Do not invent numbers.\n"
            f"Tool results: {json.dumps([r.model_dump() for r in results], default=str)}"
        )
        messages = [Message(role="system", content=system), *history[-4:]]
        messages.append(Message(role="user", content=query))
        try:
            text = (await self.llm.complete(messages, temperature=0.2)).strip()
            if text:
                return text, "llm"
        except LLMError as exc:
            logger.warning("llm answer failed", extra={"agent": self.name, "error": str(exc)})
        return self.format_answer(query, results), "template"


def errors_text(results: list[ToolResult]) -> str:
    errs = [f"{r.tool}: {r.error}" for r in results if not r.ok]
    return ("Some lookups failed — " + "; ".join(errs)) if errs else ""
