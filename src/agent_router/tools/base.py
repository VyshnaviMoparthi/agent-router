"""Tool interface, registry, and safe execution (validation + timeout + error capture)."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

ToolFn = Callable[[Any], Any | Awaitable[Any]]


class ToolError(Exception):
    """Raised by a tool for an expected, user-facing failure (e.g. unknown SKU)."""


class ToolResult(BaseModel):
    tool: str
    args: dict[str, Any]
    ok: bool
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0


class Tool:
    def __init__(
        self, name: str, description: str, args_model: type[BaseModel], fn: ToolFn
    ) -> None:
        self.name = name
        self.description = description
        self.args_model = args_model
        self._fn = fn

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.args_model.model_json_schema(),
        }

    async def run(self, args: dict[str, Any], *, timeout_s: float) -> ToolResult:
        start = time.perf_counter()

        def done(**kw: Any) -> ToolResult:
            ms = round((time.perf_counter() - start) * 1000, 2)
            return ToolResult(tool=self.name, args=args, duration_ms=ms, **kw)

        try:
            parsed = self.args_model.model_validate(args)
        except ValidationError as exc:
            return done(ok=False, error=f"invalid arguments: {exc.errors(include_url=False)}")

        try:
            result = self._fn(parsed)
            if inspect.isawaitable(result):
                result = await asyncio.wait_for(result, timeout=timeout_s)
            return done(ok=True, output=result)
        except ToolError as exc:
            return done(ok=False, error=str(exc))
        except TimeoutError:
            return done(ok=False, error=f"timed out after {timeout_s}s")
        except Exception:  # noqa: BLE001 - never let a tool crash the request
            logger.exception("tool crashed", extra={"tool": self.name})
            return done(ok=False, error="internal tool error")


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def subset(self, names: list[str]) -> list[Tool]:
        missing = [n for n in names if n not in self._tools]
        if missing:
            raise KeyError(f"unknown tools: {missing}")
        return [self._tools[n] for n in names]

    def names(self) -> list[str]:
        return list(self._tools)
