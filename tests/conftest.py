from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

import pytest

from agent_router.config import DEFAULT_DATA_PATH, Settings
from agent_router.data_store import DataStore
from agent_router.tools import ToolRegistry, build_default_registry

T = TypeVar("T")


def run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


@pytest.fixture
def settings() -> Settings:
    return Settings(environment="test", log_level="WARNING", data_path=DEFAULT_DATA_PATH)


@pytest.fixture
def store() -> DataStore:
    return DataStore.from_file(DEFAULT_DATA_PATH)


@pytest.fixture
def registry(store: DataStore) -> ToolRegistry:
    return build_default_registry(store)
