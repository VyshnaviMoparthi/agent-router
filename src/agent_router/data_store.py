"""Read-only data store backed by a JSON file.

In a real deployment this is where you would plug in a WMS/ERP API or a database.
Agents and tools only depend on the methods below, so swapping the backend is easy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class InventoryItem(BaseModel):
    sku: str
    name: str
    warehouse: str
    on_hand: int
    reorder_point: int
    unit_cost: float

    @property
    def below_reorder_point(self) -> bool:
        return self.on_hand <= self.reorder_point


class PurchaseOrder(BaseModel):
    order_id: str
    supplier: str
    sku: str
    qty: int
    status: str
    eta: str
    promised: str


class FaqEntry(BaseModel):
    q: str
    a: str


class DataStore:
    def __init__(self, raw: dict[str, Any]) -> None:
        self._inventory = {i["sku"].upper(): InventoryItem(**i) for i in raw.get("inventory", [])}
        self._orders = {o["order_id"].upper(): PurchaseOrder(**o) for o in raw.get("orders", [])}
        self._sales = {k.upper(): list(v) for k, v in raw.get("sales_history", {}).items()}
        self._faq = [FaqEntry(**f) for f in raw.get("faq", [])]

    @classmethod
    def from_file(cls, path: Path) -> DataStore:
        with path.open(encoding="utf-8") as fh:
            return cls(json.load(fh))

    # Inventory
    def get_item(self, sku: str) -> InventoryItem | None:
        return self._inventory.get(sku.upper())

    def all_items(self) -> list[InventoryItem]:
        return list(self._inventory.values())

    def find_items_by_name(self, text: str) -> list[InventoryItem]:
        words = {w for w in text.lower().split() if len(w) > 2}
        return [i for i in self._inventory.values() if words & set(i.name.lower().split())]

    # Orders
    def get_order(self, order_id: str) -> PurchaseOrder | None:
        return self._orders.get(order_id.upper())

    def all_orders(self) -> list[PurchaseOrder]:
        return list(self._orders.values())

    # Sales
    def sales_history(self, sku: str) -> list[int]:
        return list(self._sales.get(sku.upper(), []))

    # FAQ
    def faq(self) -> list[FaqEntry]:
        return list(self._faq)
