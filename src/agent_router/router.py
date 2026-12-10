"""Routing (domain) agent: picks which specialist handles a message.

Order of decisions:
1. LLM classification, used only if it names a real agent with enough confidence.
2. Keyword + entity scoring (SKU ids, PO ids, domain words).
3. Sticky routing: a follow-up with no signal goes back to the last agent in the session.
4. Default agent.
"""

from __future__ import annotations

import json
import logging
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from agent_router.agents.base import BaseAgent, find_orders, find_skus
from agent_router.llm.base import LLMClient, LLMError, Message, parse_json_object

logger = logging.getLogger(__name__)

RouteMethod = Literal["llm", "keyword", "sticky", "default", "forced"]


class RouteDecision(BaseModel):
    agent: str
    confidence: float = Field(ge=0, le=1)
    method: RouteMethod
    reason: str


class _LLMRoute(BaseModel):
    agent: str
    confidence: float = Field(ge=0, le=1)
    reason: str = ""


class Router:
    def __init__(
        self,
        agents: dict[str, BaseAgent],
        llm: LLMClient,
        *,
        default_agent: str,
        min_confidence: float,
    ) -> None:
        if default_agent not in agents:
            raise ValueError(f"default agent {default_agent!r} is not registered")
        self.agents = agents
        self.llm = llm
        self.default_agent = default_agent
        self.min_confidence = min_confidence

    async def route(
        self, query: str, history: list[Message], last_agent: str | None = None
    ) -> RouteDecision:
        llm_decision = await self._llm_route(query, history)
        if llm_decision is not None:
            return llm_decision

        scores = self.keyword_scores(query)
        best = max(scores, key=lambda name: scores[name])
        total = sum(scores.values())
        if scores[best] > 0:
            return RouteDecision(
                agent=best,
                confidence=round(scores[best] / total, 3),
                method="keyword",
                reason=f"keyword scores: {scores}",
            )
        if last_agent in self.agents:
            assert last_agent is not None
            return RouteDecision(
                agent=last_agent,
                confidence=0.3,
                method="sticky",
                reason="no clear signal; continuing with the previous agent",
            )
        return RouteDecision(
            agent=self.default_agent, confidence=0.0, method="default", reason="no signal"
        )

    def keyword_scores(self, query: str) -> dict[str, float]:
        text = f" {query.lower()} "
        scores: dict[str, float] = {}
        for name, agent in self.agents.items():
            scores[name] = float(sum(1 for kw in agent.keywords if kw in text))
        # Strong entity signals.
        if find_orders(query) and "orders" in scores:
            scores["orders"] += 2
        if find_skus(query):
            for name in ("inventory", "forecast"):
                if name in scores and scores[name] > 0:
                    scores[name] += 1
            if "inventory" in scores and all(v == 0 for v in scores.values()):
                scores["inventory"] = 1
        return scores

    async def _llm_route(self, query: str, history: list[Message]) -> RouteDecision | None:
        catalog = json.dumps({n: a.description for n, a in self.agents.items()})
        system = (
            "You route user messages to the best specialist agent.\n"
            f"Agents: {catalog}\n"
            'Reply with JSON only: {"agent": "<name>", "confidence": <0-1>, "reason": "<short>"}'
        )
        messages = [Message(role="system", content=system), *history[-4:]]
        messages.append(Message(role="user", content=query))
        try:
            data = parse_json_object(await self.llm.complete(messages, json_mode=True))
            if data is None:
                return None
            parsed = _LLMRoute.model_validate(data)
        except (LLMError, ValidationError) as exc:
            logger.warning("llm routing failed", extra={"error": str(exc)})
            return None
        if parsed.agent not in self.agents or parsed.confidence < self.min_confidence:
            logger.info(
                "llm route rejected",
                extra={"agent": parsed.agent, "confidence": parsed.confidence},
            )
            return None
        return RouteDecision(
            agent=parsed.agent,
            confidence=parsed.confidence,
            method="llm",
            reason=parsed.reason or "llm classification",
        )
