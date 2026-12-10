"""FastAPI app: auth, rate limiting, request ids, health checks, metrics."""

from __future__ import annotations

import hmac
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse, PlainTextResponse

from agent_router import __version__
from agent_router.config import Settings, get_settings
from agent_router.llm import LLMClient
from agent_router.logging_config import configure_logging, request_id_var
from agent_router.orchestrator import ChatRequest, ChatResponse, Orchestrator, UnknownAgentError
from agent_router.ratelimit import RateLimiter

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, llm: LLMClient | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    orchestrator = Orchestrator.from_settings(settings, llm=llm)
    limiter = RateLimiter(settings.rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "starting",
            extra={
                "env": settings.environment,
                "llm": orchestrator.llm.name,
                "version": __version__,
            },
        )
        yield
        await orchestrator.aclose()

    app = FastAPI(
        title="Agent Router",
        version=__version__,
        description="Routes supply chain questions to specialist AI agents.",
        lifespan=lifespan,
    )
    app.state.orchestrator = orchestrator

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(rid[:64])
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["x-request-id"] = rid[:64]
        return response

    def require_api_key(x_api_key: str | None = Header(default=None)) -> str | None:
        if not settings.api_keys:
            return None
        if x_api_key and any(hmac.compare_digest(x_api_key, k) for k in settings.api_keys):
            return x_api_key
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing X-API-Key")

    def rate_limit(request: Request, api_key: str | None = Depends(require_api_key)) -> None:
        client = request.client.host if request.client else "unknown"
        key = f"key:{api_key}" if api_key else f"ip:{client}"
        allowed, retry_after = limiter.allow(key)
        if not allowed:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                "rate limit exceeded",
                headers={"Retry-After": str(max(1, int(retry_after + 0.999)))},
            )

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error")
        return JSONResponse(
            status_code=500,
            content={"error": "internal_error", "request_id": request_id_var.get()},
        )

    @app.get("/health", tags=["ops"])
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/ready", tags=["ops"])
    async def ready() -> dict[str, object]:
        return {
            "status": "ready",
            "llm": orchestrator.llm.name,
            "agents": list(orchestrator.agents),
            "active_sessions": len(orchestrator.sessions),
        }

    @app.get("/metrics", tags=["ops"], response_class=PlainTextResponse)
    async def metrics() -> str:
        return orchestrator.metrics.render()

    @app.get("/v1/agents", tags=["agents"], dependencies=[Depends(require_api_key)])
    async def list_agents() -> list[dict[str, object]]:
        return [
            {"name": a.name, "description": a.description, "tools": list(a.tool_names)}
            for a in orchestrator.agents.values()
        ]

    @app.post(
        "/v1/chat", response_model=ChatResponse, tags=["agents"], dependencies=[Depends(rate_limit)]
    )
    async def chat(req: ChatRequest) -> ChatResponse:
        if len(req.message) > settings.max_message_chars:
            raise HTTPException(
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                f"message longer than {settings.max_message_chars} characters",
            )
        try:
            return await orchestrator.handle(req)
        except UnknownAgentError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"unknown agent: {exc}") from exc

    @app.delete(
        "/v1/sessions/{session_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["agents"],
        dependencies=[Depends(require_api_key)],
    )
    async def end_session(session_id: str) -> Response:
        if not await orchestrator.sessions.delete(session_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "session not found")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return app
