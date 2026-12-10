from __future__ import annotations

import json

import pytest

from agent_router.agents import build_agents
from agent_router.data_store import DataStore
from agent_router.llm import FakeLLM, Message, ScriptedLLM
from agent_router.router import Router
from agent_router.tools import ToolRegistry
from conftest import run


def make_router(llm, registry: ToolRegistry, store: DataStore, min_conf: float = 0.5) -> Router:  # type: ignore[no-untyped-def]
    agents = build_agents(llm, registry, store, tool_timeout_s=1.0)
    return Router(agents, llm, default_agent="knowledge", min_confidence=min_conf)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("How many units of SKU-1001 are on hand?", "inventory"),
        ("Show me low stock items", "inventory"),
        ("What's the ETA for PO-5004?", "orders"),
        ("Which supplier deliveries are late?", "orders"),
        ("Forecast demand for SKU-1003 next 6 weeks", "forecast"),
        ("What is safety stock?", "knowledge"),
        ("SKU-1004", "inventory"),
    ],
)
def test_keyword_routing(
    query: str, expected: str, registry: ToolRegistry, store: DataStore
) -> None:
    router = make_router(FakeLLM(), registry, store)
    decision = run(router.route(query, []))
    assert decision.agent == expected
    assert decision.method == "keyword"


def test_default_and_sticky_routing(registry: ToolRegistry, store: DataStore) -> None:
    router = make_router(FakeLLM(), registry, store)
    assert run(router.route("hello there", [])).method == "default"
    sticky = run(router.route("and the other one?", [], last_agent="orders"))
    assert (sticky.agent, sticky.method) == ("orders", "sticky")


def test_llm_routing_used_when_confident(registry: ToolRegistry, store: DataStore) -> None:
    llm = ScriptedLLM(
        lambda msgs, js: (
            json.dumps({"agent": "forecast", "confidence": 0.9, "reason": "demand"})
            if js and "route user messages" in msgs[0].content
            else ""
        )
    )
    router = make_router(llm, registry, store)
    decision = run(router.route("will eggs sell more?", []))
    assert (decision.agent, decision.method) == ("forecast", "llm")


@pytest.mark.parametrize(
    "reply",
    [
        json.dumps({"agent": "forecast", "confidence": 0.1}),  # low confidence
        json.dumps({"agent": "hacker", "confidence": 0.99}),  # unknown agent
        "not json at all",
        "__raise__",  # LLM error
    ],
)
def test_bad_llm_routes_fall_back(reply: str, registry: ToolRegistry, store: DataStore) -> None:
    router = make_router(ScriptedLLM(lambda m, js: reply), registry, store)
    decision = run(router.route("Where is PO-5001?", []))
    assert (decision.agent, decision.method) == ("orders", "keyword")


def test_agent_uses_llm_plan_and_answer(registry: ToolRegistry, store: DataStore) -> None:
    def responder(msgs: list[Message], js: bool) -> str:
        if js:
            return json.dumps({"calls": [{"tool": "get_order", "args": {"order_id": "PO-5003"}}]})
        assert "PO-5003" in msgs[0].content  # tool results are in the prompt
        return "PO-5003 was delivered."

    agents = build_agents(ScriptedLLM(responder), registry, store, tool_timeout_s=1.0)
    result = run(agents["orders"].run("status of the bakery order?", []))
    assert result.planned_by == "llm" and result.answered_by == "llm"
    assert result.tool_results[0].output["status"] == "delivered"
    assert result.answer == "PO-5003 was delivered."


def test_agent_rejects_plan_with_tool_it_does_not_own(
    registry: ToolRegistry, store: DataStore
) -> None:
    # The orders agent must not be able to call inventory tools, even if the LLM asks.
    llm = ScriptedLLM(
        lambda m, js: (
            json.dumps({"calls": [{"tool": "get_stock", "args": {"sku": "SKU-1001"}}]})
            if js
            else ""
        )
    )
    agents = build_agents(llm, registry, store, tool_timeout_s=1.0)
    result = run(agents["orders"].run("where is PO-5001", []))
    assert result.planned_by == "rules"
    assert [r.tool for r in result.tool_results] == ["get_order"]


def test_forecast_agent_asks_for_sku_when_missing(registry: ToolRegistry, store: DataStore) -> None:
    agents = build_agents(FakeLLM(), registry, store, tool_timeout_s=1.0)
    result = run(agents["forecast"].run("forecast demand please", []))
    assert result.tool_results == []
    assert "Which SKU" in result.answer


def test_inventory_agent_reports_unknown_sku(registry: ToolRegistry, store: DataStore) -> None:
    agents = build_agents(FakeLLM(), registry, store, tool_timeout_s=1.0)
    result = run(agents["inventory"].run("stock for SKU-0000", []))
    assert "unknown SKU" in result.answer
