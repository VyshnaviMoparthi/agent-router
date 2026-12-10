from __future__ import annotations

import pytest

from agent_router.config import Settings
from agent_router.orchestrator import ChatRequest, Orchestrator, UnknownAgentError
from agent_router.ratelimit import RateLimiter
from agent_router.sessions import SessionStore
from conftest import run


def test_end_to_end_with_session(settings: Settings) -> None:
    orch = Orchestrator.from_settings(settings)
    first = run(orch.handle(ChatRequest(message="Where is PO-5002?")))
    assert first.agent == "orders"
    assert "delayed" in first.answer
    assert {s.name for s in first.trace} >= {"route", "agent.orders", "session.save"}

    # Follow-up with no clear signal sticks to the same agent and session.
    second = run(
        orch.handle(ChatRequest(message="ok thanks, anything else?", session_id=first.session_id))
    )
    assert second.session_id == first.session_id
    assert second.route.method == "sticky"
    assert second.agent == "orders"

    metrics = orch.metrics.render()
    assert 'agent_router_requests_total{agent="orders",route_method="keyword"} 1' in metrics
    assert "agent_router_request_seconds_count 2" in metrics


def test_forced_agent(settings: Settings) -> None:
    orch = Orchestrator.from_settings(settings)
    resp = run(orch.handle(ChatRequest(message="SKU-1006", agent="forecast")))
    assert resp.agent == "forecast" and resp.route.method == "forced"
    with pytest.raises(UnknownAgentError):
        run(orch.handle(ChatRequest(message="hi", agent="nope")))


def test_session_ttl_and_history_cap() -> None:
    now = [0.0]
    store = SessionStore(ttl_s=10, max_turns=2, clock=lambda: now[0])

    async def scenario() -> None:
        s = await store.get_or_create(None)
        for i in range(5):
            await store.append(s, f"q{i}", f"a{i}", "inventory")
        assert [m.content for m in s.turns] == ["q3", "a3", "q4", "a4"]
        now[0] = 11
        again = await store.get_or_create(s.id)
        assert again.turns == []  # expired, so a fresh session

    run(scenario())


def test_rate_limiter_refills() -> None:
    now = [0.0]
    limiter = RateLimiter(per_minute=2, clock=lambda: now[0])
    assert limiter.allow("k")[0]
    assert limiter.allow("k")[0]
    allowed, retry = limiter.allow("k")
    assert not allowed and retry == 30.0
    now[0] = 30
    assert limiter.allow("k")[0]
    assert limiter.allow("other")[0]  # keys are independent


def test_settings_from_env() -> None:
    s = Settings.from_env(
        {
            "AGENT_ROUTER_API_KEYS": "a, b ,",
            "AGENT_ROUTER_RATE_LIMIT_PER_MINUTE": "5",
            "OPENAI_API_KEY": "sk-test",
        }
    )
    assert s.api_keys == ["a", "b"]
    assert s.rate_limit_per_minute == 5
    assert s.openai_api_key == "sk-test"
