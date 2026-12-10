"""Agents."""

from agent_router.agents.base import AgentResult, BaseAgent, ToolCall
from agent_router.agents.specialists import (
    ForecastAgent,
    InventoryAgent,
    KnowledgeAgent,
    OrdersAgent,
)
from agent_router.data_store import DataStore
from agent_router.llm.base import LLMClient
from agent_router.tools.base import ToolRegistry


def build_agents(
    llm: LLMClient, registry: ToolRegistry, store: DataStore, *, tool_timeout_s: float
) -> dict[str, BaseAgent]:
    agents: list[BaseAgent] = [
        InventoryAgent(llm, registry, store, tool_timeout_s=tool_timeout_s),
        OrdersAgent(llm, registry, tool_timeout_s=tool_timeout_s),
        ForecastAgent(llm, registry, store, tool_timeout_s=tool_timeout_s),
        KnowledgeAgent(llm, registry, tool_timeout_s=tool_timeout_s),
    ]
    return {a.name: a for a in agents}


__all__ = [
    "AgentResult",
    "BaseAgent",
    "ForecastAgent",
    "InventoryAgent",
    "KnowledgeAgent",
    "OrdersAgent",
    "ToolCall",
    "build_agents",
]
