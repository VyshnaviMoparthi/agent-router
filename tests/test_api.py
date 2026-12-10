from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from agent_router.api import create_app  # noqa: E402
from agent_router.config import Settings  # noqa: E402


def client(settings: Settings, **overrides: object) -> TestClient:
    return TestClient(create_app(settings.model_copy(update=overrides)))


def test_health_ready_metrics(settings: Settings) -> None:
    with client(settings) as c:
        assert c.get("/health").json()["status"] == "ok"
        ready = c.get("/ready").json()
        assert ready["llm"] == "fake"
        assert set(ready["agents"]) == {"inventory", "orders", "forecast", "knowledge"}
        assert "agent_router_errors_total 0" in c.get("/metrics").text


def test_chat_flow(settings: Settings) -> None:
    with client(settings) as c:
        r = c.post(
            "/v1/chat", json={"message": "Any delayed orders?"}, headers={"x-request-id": "abc"}
        )
        assert r.status_code == 200
        body = r.json()
        assert body["agent"] == "orders"
        assert body["request_id"] == "abc"
        assert r.headers["x-request-id"] == "abc"
        sid = body["session_id"]
        assert c.delete(f"/v1/sessions/{sid}").status_code == 204
        assert c.delete(f"/v1/sessions/{sid}").status_code == 404


def test_validation_errors(settings: Settings) -> None:
    with client(settings, max_message_chars=10) as c:
        assert c.post("/v1/chat", json={"message": ""}).status_code == 422
        assert c.post("/v1/chat", json={"message": "x" * 11}).status_code == 413
        assert c.post("/v1/chat", json={"message": "hi", "agent": "nope"}).status_code == 400
        bad_sid = c.post("/v1/chat", json={"message": "hi", "session_id": "../etc"})
        assert bad_sid.status_code == 422


def test_api_key_auth(settings: Settings) -> None:
    with client(settings, api_keys=["secret"]) as c:
        assert c.get("/v1/agents").status_code == 401
        assert c.get("/v1/agents", headers={"x-api-key": "wrong"}).status_code == 401
        assert c.get("/v1/agents", headers={"x-api-key": "secret"}).status_code == 200
        assert c.get("/health").status_code == 200  # ops endpoints stay open


def test_rate_limit(settings: Settings) -> None:
    with client(settings, rate_limit_per_minute=2) as c:
        for _ in range(2):
            assert c.post("/v1/chat", json={"message": "low stock"}).status_code == 200
        r = c.post("/v1/chat", json={"message": "low stock"})
        assert r.status_code == 429
        assert int(r.headers["retry-after"]) >= 1
