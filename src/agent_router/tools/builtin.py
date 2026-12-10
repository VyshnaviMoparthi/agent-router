"""Built-in supply chain tools."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from agent_router.data_store import DataStore
from agent_router.tools.base import Tool, ToolError, ToolRegistry


class SkuArgs(BaseModel):
    sku: str = Field(pattern=r"^[A-Za-z]+-\d+$", description="Item SKU, e.g. SKU-1001")


class ThresholdArgs(BaseModel):
    warehouse: str | None = Field(default=None, description="Optional warehouse code filter")


class OrderArgs(BaseModel):
    order_id: str = Field(pattern=r"^[A-Za-z]+-\d+$", description="Purchase order id, e.g. PO-5001")


class NoArgs(BaseModel):
    pass


class ForecastArgs(BaseModel):
    sku: str = Field(pattern=r"^[A-Za-z]+-\d+$")
    window: int = Field(default=4, ge=2, le=12, description="Weeks in the moving average")
    horizon: int = Field(default=4, ge=1, le=12, description="Weeks to forecast")


class SearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=2, ge=1, le=5)


_WORD = re.compile(r"[a-z]+")
_STOP = {"the", "a", "an", "is", "what", "how", "do", "i", "does", "of", "to", "and", "mean", "we"}


def _tokens(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def build_default_registry(store: DataStore) -> ToolRegistry:
    def get_stock(args: SkuArgs) -> dict[str, Any]:
        item = store.get_item(args.sku)
        if item is None:
            raise ToolError(f"unknown SKU {args.sku.upper()}")
        return {**item.model_dump(), "below_reorder_point": item.below_reorder_point}

    def low_stock(args: ThresholdArgs) -> list[dict[str, Any]]:
        items = [i for i in store.all_items() if i.below_reorder_point]
        if args.warehouse:
            items = [i for i in items if i.warehouse.upper() == args.warehouse.upper()]
        return [
            {
                "sku": i.sku,
                "name": i.name,
                "warehouse": i.warehouse,
                "on_hand": i.on_hand,
                "reorder_point": i.reorder_point,
                "shortfall": i.reorder_point - i.on_hand,
            }
            for i in sorted(items, key=lambda i: i.on_hand - i.reorder_point)
        ]

    def get_order(args: OrderArgs) -> dict[str, Any]:
        order = store.get_order(args.order_id)
        if order is None:
            raise ToolError(f"unknown order {args.order_id.upper()}")
        return order.model_dump()

    def delayed_orders(_: NoArgs) -> list[dict[str, Any]]:
        return [o.model_dump() for o in store.all_orders() if o.status == "delayed"]

    def forecast_demand(args: ForecastArgs) -> dict[str, Any]:
        history = store.sales_history(args.sku)
        if len(history) < args.window:
            raise ToolError(f"not enough sales history for {args.sku.upper()}")
        recent = history[-args.window :]
        base = sum(recent) / len(recent)
        # Average week-over-week change across the window, used as a simple trend.
        trend = (recent[-1] - recent[0]) / (len(recent) - 1)
        forecast = [max(0, round(base + trend * (h + 1))) for h in range(args.horizon)]
        item = store.get_item(args.sku)
        weeks_of_cover = None
        if item is not None and forecast[0] > 0:
            weeks_of_cover = round(item.on_hand / forecast[0], 2)
        return {
            "sku": args.sku.upper(),
            "method": f"{args.window}-week moving average + linear trend",
            "history": history,
            "forecast": forecast,
            "weekly_trend": round(trend, 2),
            "weeks_of_cover": weeks_of_cover,
        }

    def search_faq(args: SearchArgs) -> list[dict[str, Any]]:
        q = _tokens(args.query)
        scored = []
        for entry in store.faq():
            overlap = len(q & _tokens(entry.q))
            if overlap:
                scored.append((overlap, entry))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [{"question": e.q, "answer": e.a, "score": s} for s, e in scored[: args.top_k]]

    registry = ToolRegistry()
    registry.register(Tool("get_stock", "Get stock level for one SKU", SkuArgs, get_stock))
    registry.register(
        Tool("low_stock", "List SKUs at or below their reorder point", ThresholdArgs, low_stock)
    )
    registry.register(Tool("get_order", "Get status of a purchase order", OrderArgs, get_order))
    registry.register(
        Tool("delayed_orders", "List delayed purchase orders", NoArgs, delayed_orders)
    )
    registry.register(
        Tool("forecast_demand", "Forecast weekly demand for a SKU", ForecastArgs, forecast_demand)
    )
    registry.register(
        Tool("search_faq", "Search the supply chain knowledge base", SearchArgs, search_faq)
    )
    return registry
