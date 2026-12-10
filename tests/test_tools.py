from __future__ import annotations

import asyncio

from pydantic import BaseModel

from agent_router.tools import Tool, ToolRegistry
from conftest import run


def call(registry: ToolRegistry, name: str, **args: object):  # type: ignore[no-untyped-def]
    tool = registry.get(name)
    assert tool is not None
    return run(tool.run(dict(args), timeout_s=1.0))


def test_get_stock_ok(registry: ToolRegistry) -> None:
    res = call(registry, "get_stock", sku="sku-1002")
    assert res.ok
    assert res.output["on_hand"] == 95
    assert res.output["below_reorder_point"] is True


def test_get_stock_unknown_sku(registry: ToolRegistry) -> None:
    res = call(registry, "get_stock", sku="SKU-9999")
    assert not res.ok
    assert "unknown SKU" in (res.error or "")


def test_invalid_args_are_rejected(registry: ToolRegistry) -> None:
    res = call(registry, "get_stock", sku="not a sku; DROP TABLE")
    assert not res.ok
    assert res.error and res.error.startswith("invalid arguments")


def test_low_stock_sorted_and_filtered(registry: ToolRegistry) -> None:
    res = call(registry, "low_stock")
    skus = [i["sku"] for i in res.output]
    assert skus[0] == "SKU-1005"  # out of stock = worst
    assert set(skus) == {"SKU-1002", "SKU-1003", "SKU-1005"}
    only_dal = call(registry, "low_stock", warehouse="dal-01")
    assert [i["sku"] for i in only_dal.output] == ["SKU-1002"]


def test_orders(registry: ToolRegistry) -> None:
    assert call(registry, "get_order", order_id="PO-5001").output["status"] == "in_transit"
    delayed = call(registry, "delayed_orders").output
    assert {o["order_id"] for o in delayed} == {"PO-5002", "PO-5005"}


def test_forecast(registry: ToolRegistry) -> None:
    res = call(registry, "forecast_demand", sku="SKU-1001", window=4, horizon=2)
    assert res.ok
    # last 4 weeks: 428, 415, 440, 452 -> mean 433.75, trend (452-428)/3 = 8
    assert res.output["forecast"] == [442, 450]
    assert res.output["weekly_trend"] == 8.0


def test_forecast_bounds(registry: ToolRegistry) -> None:
    assert not call(registry, "forecast_demand", sku="SKU-1001", horizon=99).ok


def test_search_faq(registry: ToolRegistry) -> None:
    hits = call(registry, "search_faq", query="what is lead time?").output
    assert hits and "Lead time" in hits[0]["answer"]


def test_tool_timeout_and_crash_are_contained() -> None:
    class A(BaseModel):
        pass

    async def slow(_: A) -> None:
        await asyncio.sleep(2)

    def boom(_: A) -> None:
        raise RuntimeError("secret internals")

    t1 = run(Tool("slow", "", A, slow).run({}, timeout_s=0.05))
    assert not t1.ok and "timed out" in (t1.error or "")
    t2 = run(Tool("boom", "", A, boom).run({}, timeout_s=1))
    assert not t2.ok and t2.error == "internal tool error"


def test_registry_rejects_duplicates(registry: ToolRegistry) -> None:
    tool = registry.get("get_stock")
    assert tool is not None
    try:
        registry.register(tool)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
