"""Specialist agents."""

from __future__ import annotations

import re

from agent_router.agents.base import (
    WAREHOUSE_RE,
    BaseAgent,
    ToolCall,
    errors_text,
    find_orders,
    find_skus,
)
from agent_router.data_store import DataStore
from agent_router.llm.base import LLMClient
from agent_router.tools.base import ToolRegistry, ToolResult

HORIZON_RE = re.compile(r"next\s+(\d{1,2})\s+weeks?", re.IGNORECASE)


class _NameLookupMixin:
    store: DataStore

    def skus_in(self, query: str) -> list[str]:
        skus = find_skus(query)
        if not skus:
            skus = [i.sku for i in self.store.find_items_by_name(query)]
        return skus


class InventoryAgent(_NameLookupMixin, BaseAgent):
    name = "inventory"
    description = "Answers questions about stock levels, reorder points and low-stock items."
    keywords = (
        "stock",
        "inventory",
        "on hand",
        "reorder",
        "out of stock",
        "low stock",
        "warehouse",
        "how many",
        "units",
        "shortage",
    )
    tool_names = ("get_stock", "low_stock")

    def __init__(
        self, llm: LLMClient, registry: ToolRegistry, store: DataStore, *, tool_timeout_s: float
    ) -> None:
        super().__init__(llm, registry, tool_timeout_s=tool_timeout_s)
        self.store = store

    def fallback_plan(self, query: str) -> list[ToolCall]:
        skus = self.skus_in(query)
        if skus:
            return [ToolCall(tool="get_stock", args={"sku": s}) for s in skus]
        wh = WAREHOUSE_RE.search(query)
        return [ToolCall(tool="low_stock", args={"warehouse": wh.group(1)} if wh else {})]

    def format_answer(self, query: str, results: list[ToolResult]) -> str:
        lines: list[str] = []
        for r in results:
            if not r.ok:
                continue
            if r.tool == "get_stock":
                o = r.output
                flag = (
                    " — at or below reorder point, reorder now" if o["below_reorder_point"] else ""
                )
                lines.append(
                    f"{o['sku']} ({o['name']}) at {o['warehouse']}: {o['on_hand']} on hand, "
                    f"reorder point {o['reorder_point']}{flag}."
                )
            elif r.tool == "low_stock":
                if not r.output:
                    lines.append("No items are at or below their reorder point.")
                else:
                    lines.append(f"{len(r.output)} item(s) at or below reorder point:")
                    lines += [
                        f"- {i['sku']} {i['name']} ({i['warehouse']}): {i['on_hand']} on hand, "
                        f"short by {i['shortfall']}"
                        for i in r.output
                    ]
        err = errors_text(results)
        return "\n".join(filter(None, [*lines, err])) or "I couldn't find matching inventory."


class OrdersAgent(BaseAgent):
    name = "orders"
    description = "Tracks purchase orders, shipments, ETAs and supplier delays."
    keywords = (
        "order",
        "po",
        "purchase order",
        "shipment",
        "delivery",
        "eta",
        "delayed",
        "late",
        "supplier",
        "arrive",
        "tracking",
        "in transit",
    )
    tool_names = ("get_order", "delayed_orders")

    def fallback_plan(self, query: str) -> list[ToolCall]:
        orders = find_orders(query)
        if orders:
            return [ToolCall(tool="get_order", args={"order_id": o}) for o in orders]
        return [ToolCall(tool="delayed_orders")]

    def format_answer(self, query: str, results: list[ToolResult]) -> str:
        lines: list[str] = []
        for r in results:
            if not r.ok:
                continue
            if r.tool == "get_order":
                o = r.output
                lines.append(
                    f"{o['order_id']} from {o['supplier']} ({o['qty']} x {o['sku']}): "
                    f"status {o['status'].replace('_', ' ')}, ETA {o['eta']} "
                    f"(promised {o['promised']})."
                )
            elif r.tool == "delayed_orders":
                if not r.output:
                    lines.append("No purchase orders are delayed right now.")
                else:
                    lines.append(f"{len(r.output)} delayed order(s):")
                    lines += [
                        f"- {o['order_id']} from {o['supplier']}: promised {o['promised']}, "
                        f"new ETA {o['eta']}"
                        for o in r.output
                    ]
        err = errors_text(results)
        return "\n".join(filter(None, [*lines, err])) or "I couldn't find that order."


class ForecastAgent(_NameLookupMixin, BaseAgent):
    name = "forecast"
    description = "Forecasts weekly demand for a SKU and estimates weeks of stock cover."
    keywords = (
        "forecast",
        "demand",
        "predict",
        "projection",
        "next week",
        "next month",
        "trend",
        "weeks of cover",
        "how much will",
        "sell",
    )
    tool_names = ("forecast_demand",)

    def __init__(
        self, llm: LLMClient, registry: ToolRegistry, store: DataStore, *, tool_timeout_s: float
    ) -> None:
        super().__init__(llm, registry, tool_timeout_s=tool_timeout_s)
        self.store = store

    def fallback_plan(self, query: str) -> list[ToolCall]:
        horizon_match = HORIZON_RE.search(query)
        horizon = min(12, max(1, int(horizon_match.group(1)))) if horizon_match else 4
        return [
            ToolCall(tool="forecast_demand", args={"sku": s, "horizon": horizon})
            for s in self.skus_in(query)
        ]

    def format_answer(self, query: str, results: list[ToolResult]) -> str:
        if not results:
            return "Which SKU should I forecast? For example: 'forecast demand for SKU-1002'."
        lines: list[str] = []
        for r in results:
            if not r.ok:
                continue
            o = r.output
            weeks = ", ".join(str(v) for v in o["forecast"])
            direction = (
                "up" if o["weekly_trend"] > 0 else "down" if o["weekly_trend"] < 0 else "flat"
            )
            cover = (
                f" Current stock covers about {o['weeks_of_cover']} week(s)."
                if o["weeks_of_cover"] is not None
                else ""
            )
            lines.append(
                f"{o['sku']} forecast for the next {len(o['forecast'])} week(s): {weeks} units "
                f"(trend {direction}, {o['weekly_trend']:+} per week; {o['method']}).{cover}"
            )
        err = errors_text(results)
        return "\n".join(filter(None, [*lines, err])) or "I couldn't build a forecast."


class KnowledgeAgent(BaseAgent):
    name = "knowledge"
    description = "Answers general supply chain questions from the team knowledge base."
    keywords = (
        "what is",
        "what does",
        "explain",
        "define",
        "meaning",
        "how do i",
        "policy",
        "process",
        "escalate",
        "safety stock",
        "lead time",
    )
    tool_names = ("search_faq",)

    def fallback_plan(self, query: str) -> list[ToolCall]:
        return [ToolCall(tool="search_faq", args={"query": query[:500]})]

    def format_answer(self, query: str, results: list[ToolResult]) -> str:
        hits = [h for r in results if r.ok for h in r.output]
        if not hits:
            return (
                "I don't have an answer for that in the knowledge base. "
                "Try asking about stock, purchase orders, or demand forecasts."
            )
        return str(hits[0]["answer"])
