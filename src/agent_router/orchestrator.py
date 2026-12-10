"""Orchestrator: session -> route -> run agent -> save turn, with tracing and metrics."""

from __future__ import annotations

import logging
import time
import uuid

from pydantic import BaseModel, Field

from agent_router.agents import BaseAgent, build_agents
from agent_router.config import Settings
from agent_router.data_store import DataStore
from agent_router.llm import LLMClient, build_llm
from agent_router.logging_config import request_id_var
from agent_router.observability import Metrics, Span, Tracer
from agent_router.router import RouteDecision, Router
from agent_router.sessions import SessionStore
from agent_router.tools import ToolResult, build_default_registry

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    agent: str | None = Field(default=None, description="Optional: skip routing, use this agent")


class ChatResponse(BaseModel):
    request_id: str
    session_id: str
    agent: str
    answer: str
    route: RouteDecision
    planned_by: str
    answered_by: str
    tool_calls: list[ToolResult]
    trace: list[Span]
    latency_ms: float


class UnknownAgentError(ValueError):
    pass


class Orchestrator:
    def __init__(
        self,
        *,
        settings: Settings,
        llm: LLMClient,
        agents: dict[str, BaseAgent],
        router: Router,
        sessions: SessionStore,
        metrics: Metrics,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.agents = agents
        self.router = router
        self.sessions = sessions
        self.metrics = metrics

    @classmethod
    def from_settings(cls, settings: Settings, llm: LLMClient | None = None) -> Orchestrator:
        llm = llm or build_llm(settings)
        store = DataStore.from_file(settings.data_path)
        registry = build_default_registry(store)
        agents = build_agents(llm, registry, store, tool_timeout_s=settings.tool_timeout_s)
        router = Router(
            agents,
            llm,
            default_agent="knowledge",
            min_confidence=settings.router_min_confidence,
        )
        sessions = SessionStore(ttl_s=settings.session_ttl_s, max_turns=settings.max_history_turns)
        return cls(
            settings=settings,
            llm=llm,
            agents=agents,
            router=router,
            sessions=sessions,
            metrics=Metrics(),
        )

    async def handle(self, req: ChatRequest) -> ChatResponse:
        start = time.perf_counter()
        request_id = request_id_var.get()
        if request_id == "-":
            request_id = uuid.uuid4().hex
        tracer = Tracer()
        message = req.message.strip()

        try:
            with tracer.span("session.load"):
                session = await self.sessions.get_or_create(req.session_id)
            history = list(session.turns)

            with tracer.span("route") as span:
                if req.agent:
                    if req.agent not in self.agents:
                        raise UnknownAgentError(req.agent)
                    route = RouteDecision(
                        agent=req.agent, confidence=1.0, method="forced", reason="set by caller"
                    )
                else:
                    route = await self.router.route(message, history, session.last_agent)
                span.detail = f"{route.agent} via {route.method}"

            with tracer.span(f"agent.{route.agent}"):
                result = await self.agents[route.agent].run(message, history)

            for r in result.tool_results:
                self.metrics.observe_tool(r.tool, r.ok)

            with tracer.span("session.save"):
                await self.sessions.append(session, message, result.answer, route.agent)
        except Exception:
            self.metrics.observe_error()
            raise

        latency_s = time.perf_counter() - start
        self.metrics.observe_request(route.agent, route.method, latency_s)
        logger.info(
            "chat handled",
            extra={
                "agent": route.agent,
                "route_method": route.method,
                "confidence": route.confidence,
                "tools": [r.tool for r in result.tool_results],
                "latency_ms": round(latency_s * 1000, 2),
            },
        )
        return ChatResponse(
            request_id=request_id,
            session_id=session.id,
            agent=route.agent,
            answer=result.answer,
            route=route,
            planned_by=result.planned_by,
            answered_by=result.answered_by,
            tool_calls=result.tool_results,
            trace=tracer.spans,
            latency_ms=round(latency_s * 1000, 2),
        )

    async def aclose(self) -> None:
        await self.llm.aclose()
