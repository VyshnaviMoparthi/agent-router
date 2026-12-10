from __future__ import annotations

import json

import pytest

httpx = pytest.importorskip("httpx")

from agent_router.llm.base import LLMError, Message  # noqa: E402
from agent_router.llm.openai_client import OpenAIClient  # noqa: E402
from conftest import run  # noqa: E402


def make_client(handler, max_retries: int = 2) -> OpenAIClient:  # type: ignore[no-untyped-def]
    transport = httpx.MockTransport(handler)
    http = httpx.AsyncClient(transport=transport, base_url="https://llm.test/v1")
    return OpenAIClient(api_key="k", model="m", client=http, max_retries=max_retries)


def ok(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_success_and_json_mode() -> None:
    seen: dict[str, object] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(json.loads(req.content))
        return ok('{"agent": "orders"}')

    client = make_client(handler)
    out = run(client.complete([Message(role="user", content="hi")], json_mode=True))
    assert out == '{"agent": "orders"}'
    assert seen["response_format"] == {"type": "json_object"}
    assert seen["model"] == "m"


def test_retries_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("agent_router.llm.openai_client.asyncio.sleep", no_sleep)
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] < 3 else ok("done")

    assert run(make_client(handler).complete([Message(role="user", content="hi")])) == "done"
    assert calls["n"] == 3


def test_non_retryable_error_fails_fast() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, json={"error": "bad key"})

    with pytest.raises(LLMError):
        run(make_client(handler).complete([Message(role="user", content="hi")]))
    assert calls["n"] == 1


def test_malformed_response() -> None:
    client = make_client(lambda req: httpx.Response(200, json={"nope": True}))
    with pytest.raises(LLMError):
        run(client.complete([Message(role="user", content="hi")]))
