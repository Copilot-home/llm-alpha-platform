"""Circuit breaker, fallback, routing strategies, tenant keys, updates, MCP scopes."""

import importlib
import os
import tempfile
from contextlib import asynccontextmanager

import httpx
import openai
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch):
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    monkeypatch.setenv("LLM_ALPHA_DB", path)
    monkeypatch.setenv("LLM_ALPHA_HEALTH_INTERVAL_SECONDS", "0")
    from llm_alpha_platform.app import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def platform():
    return importlib.import_module("llm_alpha_platform.app")


def add_provider(client, provider_id, port):
    response = client.post(
        "/api/providers",
        json={
            "id": provider_id,
            "name": provider_id,
            "kind": "openai-compatible",
            "base_url": f"http://127.0.0.1:{port}/v1",
            "metadata": {"auth_mode": "none"},
        },
    )
    assert response.status_code == 200, response.text


def add_model(client, model_id, provider_id, capabilities=("chat",), **extra):
    response = client.post(
        "/api/models",
        json={
            "id": model_id,
            "name": model_id,
            "provider_id": provider_id,
            "capabilities": list(capabilities),
            **extra,
        },
    )
    assert response.status_code == 200, response.text


def fake_http(monkeypatch, platform, replies):
    """Replace httpx.AsyncClient; replies maps a URL prefix to (status, json)."""
    calls = []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, **kwargs):
            calls.append(url)
            for prefix, (status, body) in replies.items():
                if url.startswith(prefix):
                    return httpx.Response(
                        status, json=body, request=httpx.Request("POST", url)
                    )
            raise httpx.ConnectError("no route", request=httpx.Request("POST", url))

    monkeypatch.setattr(platform.httpx, "AsyncClient", FakeClient)
    return calls


OK = (200, {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1000, "completion_tokens": 500}})


# --- Circuit breaker ------------------------------------------------------------


def test_breaker_opens_after_threshold_then_probes_and_closes(client, platform, monkeypatch):
    monkeypatch.setenv("LLM_ALPHA_BREAKER_FAILURE_THRESHOLD", "2")
    monkeypatch.setenv("LLM_ALPHA_BREAKER_COOLDOWN_SECONDS", "3600")
    add_provider(client, "p1", 9001)
    add_model(client, "m1", "p1")
    fake_http(monkeypatch, platform, {"http://127.0.0.1:9001": (500, {"error": "boom"})})

    for _ in range(2):
        assert client.post("/api/chat", json={"message": "hi", "model_id": "m1"}).status_code == 502
    health = {row["model_id"]: row for row in client.get("/api/models/health").json()}
    assert health["m1"]["state"] == "open"
    assert health["m1"]["availability"] == "cooling_down"
    assert client.post("/api/route", json={"model_id": "m1"}).status_code == 404

    # Cooldown over: one half-open probe is allowed; success closes the breaker.
    monkeypatch.setenv("LLM_ALPHA_BREAKER_COOLDOWN_SECONDS", "0")
    with platform.store.connect() as connection:
        connection.execute("UPDATE model_health SET cooldown_seconds=0")
    route = client.post("/api/route", json={"model_id": "m1"}).json()
    assert route["reason"] == "half-open probe after model cooldown"
    fake_http(monkeypatch, platform, {"http://127.0.0.1:9001": OK})
    assert client.post("/api/chat", json={"message": "hi", "model_id": "m1"}).status_code == 200
    health = {row["model_id"]: row for row in client.get("/api/models/health").json()}
    assert health["m1"]["state"] == "closed"
    assert health["m1"]["latency_ewma_ms"] is not None
    actions = {(e["action"], e["result"]) for e in client.get("/api/evidence", params={"component_id": "m1"}).json()}
    assert {("model.breaker", "open"), ("model.breaker", "closed")} <= actions


def test_auth_failure_opens_breaker_at_once_with_long_cooldown(client, platform, monkeypatch):
    add_provider(client, "p1", 9001)
    add_model(client, "m1", "p1")
    fake_http(monkeypatch, platform, {"http://127.0.0.1:9001": (401, {"error": "bad key"})})
    assert client.post("/api/chat", json={"message": "hi", "model_id": "m1"}).status_code == 502
    health = client.get("/api/models/health").json()[0]
    assert (health["state"], health["last_error"], health["cooldown_seconds"]) == ("open", "auth", 300)
    incident = client.get("/api/incidents").json()[0]
    assert (incident["component_type"], incident["kind"]) == ("provider", "credential")


def test_client_error_neither_counts_nor_falls_back(client, platform, monkeypatch):
    add_provider(client, "p1", 9001)
    add_provider(client, "p2", 9002)
    add_model(client, "m1", "p1", metadata={"fallbacks": ["m2"]})
    add_model(client, "m2", "p2")
    calls = fake_http(monkeypatch, platform, {"http://127.0.0.1:9001": (400, {"error": "bad"}), "http://127.0.0.1:9002": OK})
    assert client.post("/api/chat", json={"message": "hi", "model_id": "m1"}).status_code == 502
    assert all("9002" not in url for url in calls)
    health = client.get("/api/models/health").json()
    assert health == [] or health[0]["consecutive_failures"] == 0


# --- Fallback ---------------------------------------------------------------------


def test_chat_falls_back_and_meters_usage(client, platform, monkeypatch):
    add_provider(client, "p1", 9001)
    add_provider(client, "p2", 9002)
    add_model(client, "m1", "p1", metadata={"fallbacks": ["m2"]})
    add_model(client, "m2", "p2", cost_per_1k={"input": 0.5, "output": 2, "currency": "USD"})
    fake_http(monkeypatch, platform, {"http://127.0.0.1:9001": (503, {}), "http://127.0.0.1:9002": OK})

    assert client.post("/api/route", json={"model_id": "m1"}).json()["fallbacks"] == ["m2"]
    chat = client.post("/api/chat", json={"message": "hi", "model_id": "m1"})
    assert chat.status_code == 200
    body = chat.json()
    assert body["model_id"] == "m2"
    assert body["attempts"] == [{"model_id": "m1", "error": "server"}]
    assert body["usage"] == {"input_tokens": 1000, "output_tokens": 500, "cost": 1.5, "currency": "USD", "priced": True}
    usage = client.get("/api/usage").json()[0]
    assert (usage["component_id"], usage["units"], usage["cost"]) == ("m2", 1500, 1.5)


def test_private_requests_never_fall_back_to_a_cloud_model(client, platform, monkeypatch):
    add_provider(client, "local", 9001)
    client.post(
        "/api/providers",
        json={"id": "cloud", "name": "cloud", "kind": "openai", "base_url": "https://api.example.com/v1"},
    )
    add_model(client, "m-local", "local", metadata={"fallbacks": ["m-cloud"]})
    add_model(client, "m-cloud", "cloud")
    route = client.post("/api/route", json={"model_id": "m-local", "privacy": "private"}).json()
    assert route["fallbacks"] == []


# --- Routing strategies -------------------------------------------------------------


def test_routing_strategies(client, platform):
    add_provider(client, "p1", 9001)
    add_model(client, "cheap", "p1", cost_per_1k={"input": 0.1, "output": 0.1}, metadata={"priority": 50})
    add_model(client, "pricey", "p1", cost_per_1k={"input": 1, "output": 1}, metadata={"priority": 1})
    add_model(client, "unpriced", "p1")
    platform.model_health.success("cheap", 900)
    platform.model_health.success("pricey", 100)
    platform.model_health.success("unpriced", 500)

    def first(strategy):
        return client.post("/api/route", json={"strategy": strategy, "provider_id": "p1"}).json()

    assert first("priority")["model_id"] == "pricey"
    cost = first("cost")
    assert cost["model_id"] == "cheap" and cost["fallbacks"] == ["pricey", "unpriced"]
    assert first("latency")["model_id"] == "pricey"
    assert client.post("/api/route", json={"strategy": "random"}).status_code == 422


# --- Tenant API keys ----------------------------------------------------------------


@pytest.fixture
def gateway(client, platform, monkeypatch):
    """A tenant, two models with prices, and a fake OpenAI client per provider."""
    monkeypatch.delenv("LLM_ALPHA_GATEWAY_KEY", raising=False)
    add_provider(client, "p1", 9001)
    add_provider(client, "p2", 9002)
    add_model(client, "m1", "p1", ["responses"], cost_per_1k={"input": 1, "output": 1}, metadata={"fallbacks": ["m2"]})
    add_model(client, "m2", "p2", ["responses"], cost_per_1k={"input": 1, "output": 1})
    client.post("/api/tenants", json={"id": "acme", "name": "Acme"})
    behaviour = {"p1": "ok", "p2": "ok"}

    class Usage:
        input_tokens = 600
        output_tokens = 400

    class Response:
        usage = Usage()

        def __init__(self, model):
            self.model = model

        def model_dump(self, mode):
            return {"id": "resp", "model": self.model}

    @asynccontextmanager
    async def openai_client(provider):
        class Responses:
            async def create(self, **kwargs):
                if behaviour[provider["id"]] == "rate_limited":
                    raise openai.RateLimitError(
                        "slow down",
                        response=httpx.Response(429, request=httpx.Request("POST", "http://x")),
                        body=None,
                    )
                return Response(kwargs["model"])

        yield type("Client", (), {"responses": Responses()})()

    monkeypatch.setattr(platform, "gateway_openai_client", openai_client)
    return behaviour


def issue(client, **body):
    response = client.post("/api/tenants/acme/keys", json={"name": "ci", **body})
    assert response.status_code == 200, response.text
    return response.json()


def test_gateway_is_closed_until_a_key_exists(client, gateway):
    assert client.get("/v1/models").status_code == 503
    issue(client)
    assert client.get("/v1/models").status_code == 401


def test_tenant_key_meters_usage_and_enforces_budget(client, gateway):
    key = issue(client, budget_limit=1.5)
    assert key["key"].startswith("llma_") and "key_hash" not in key
    headers = {"Authorization": f"Bearer {key['key']}"}

    first = client.post("/v1/responses", headers=headers, json={"model": "m1", "input": "hi"})
    assert first.status_code == 200
    assert first.headers["x-llm-alpha-model"] == "m1"
    usage = client.get("/api/usage").json()[0]
    assert (usage["tenant_id"], usage["api_key_id"], usage["cost"]) == ("acme", key["id"], 1.0)
    listed = client.get("/api/tenants/acme/keys").json()[0]
    assert listed["spent"] == 1.0 and "key" not in listed

    assert client.post("/v1/responses", headers=headers, json={"model": "m1", "input": "hi"}).status_code == 200
    over = client.post("/v1/responses", headers=headers, json={"model": "m1", "input": "hi"})
    assert over.status_code == 429
    assert over.json()["error"]["code"] == "insufficient_quota"


def test_tenant_key_rate_limit_allowed_models_and_revocation(client, gateway):
    key = issue(client, rate_limit_rpm=2, allowed_models=["m2"])
    headers = {"Authorization": f"Bearer {key['key']}"}
    listed = client.get("/v1/models", headers=headers).json()["data"]
    assert [m["id"] for m in listed if not m["id"].startswith("auto")] == ["m2"]
    denied = client.post("/v1/responses", headers=headers, json={"model": "m1", "input": "hi"})
    assert denied.status_code == 403
    limited = client.post("/v1/responses", headers=headers, json={"model": "m2", "input": "hi"})
    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "rate_limit_exceeded"
    assert int(limited.headers["Retry-After"]) >= 1

    assert client.delete(f"/api/keys/{key['id']}").status_code == 200
    assert client.get("/v1/models", headers=headers).status_code == 401
    assert client.delete(f"/api/keys/{key['id']}").status_code == 404


def test_suspended_tenant_and_expired_key_are_refused(client, gateway):
    live = issue(client)
    expired = issue(client, expires_at="2020-01-01T00:00:00")
    assert client.get("/v1/models", headers={"Authorization": f"Bearer {expired['key']}"}).status_code == 401
    client.patch("/api/tenants/acme", json={"status": "suspended"})
    refused = client.get("/v1/models", headers={"Authorization": f"Bearer {live['key']}"})
    assert refused.status_code == 403
    assert refused.json()["error"]["code"] == "tenant_inactive"


def test_gateway_falls_back_on_rate_limit(client, gateway):
    gateway["p1"] = "rate_limited"
    key = issue(client)
    response = client.post(
        "/v1/responses",
        headers={"Authorization": f"Bearer {key['key']}"},
        json={"model": "m1", "input": "hi"},
    )
    assert response.status_code == 200
    assert response.headers["x-llm-alpha-model"] == "m2"
    assert response.headers["x-llm-alpha-attempts"] == "2"
    assert response.json()["model"] == "m2"


# --- Update and delete --------------------------------------------------------------


def test_patch_model_price_and_delete_with_references(client):
    add_provider(client, "p1", 9001)
    add_model(client, "m1", "p1")
    assert client.post("/api/cost/estimate", params={"model_id": "m1", "input_tokens": 1000}).json()["verified"] is False
    patched = client.patch("/api/models/m1", json={"cost_per_1k": {"input": 2, "output": 4, "currency": "USD"}})
    assert patched.status_code == 200
    estimate = client.post("/api/cost/estimate", params={"model_id": "m1", "input_tokens": 1000}).json()
    assert (estimate["estimated_cost"], estimate["verified"]) == (2.0, True)
    assert client.patch("/api/models/m1", json={}).status_code == 422
    assert client.patch("/api/models/m1", json={"capabilities": ["telepathy"]}).status_code == 422
    assert client.patch("/api/models/nope", json={"name": "x"}).status_code == 404

    blocked = client.delete("/api/providers/p1")
    assert blocked.status_code == 409
    assert blocked.json()["detail"]["referenced_by"] == {"models": ["m1"]}
    client.post("/api/agents", json={"id": "a1", "name": "A", "model_id": "m1"})
    assert client.delete("/api/models/m1").status_code == 409
    assert client.delete("/api/agents/a1").status_code == 200
    assert client.delete("/api/models/m1").status_code == 200
    assert client.delete("/api/providers/p1").status_code == 200
    updates = {e["action"] for e in client.get("/api/evidence").json()}
    assert {"model.update", "model.delete", "provider.delete", "agent.delete"} <= updates


def test_provider_patch_resets_status_and_tool_patch_voids_approval(client, platform, monkeypatch):
    add_provider(client, "p1", 9001)
    client.post("/api/providers/p1/health")
    updated = client.patch("/api/providers/p1", json={"base_url": "http://127.0.0.1:9009/v1"})
    assert updated.json()["status"] == "unknown"
    assert client.patch("/api/providers/p1", json={"kind": "openai"}).status_code == 422

    client.post("/api/tools", json={"id": "t1", "name": "T", "kind": "mcp", "endpoint": "http://127.0.0.1:9100/mcp"})
    client.post("/api/tools/t1/approval", json={"approved": True})
    client.patch("/api/tools/t1", json={"metadata": {"owner": "ops", "approval": {"approved": True}}})
    fake_http(monkeypatch, platform, {"http://127.0.0.1:9100": (200, {"jsonrpc": "2.0", "id": "1", "result": {}})})
    assert client.post("/api/tools/t1/execute", json={"method": "tools/list"}).status_code == 200
    client.patch("/api/tools/t1", json={"endpoint": "http://127.0.0.1:9101/mcp"})
    assert client.post("/api/tools/t1/execute", json={"method": "tools/list"}).status_code == 403


def test_delete_tool_used_by_agent_and_tenant_with_keys_is_refused(client):
    client.post("/api/tools", json={"id": "t1", "name": "T", "kind": "mcp"})
    client.post("/api/agents", json={"id": "a1", "name": "A", "tools": ["t1"]})
    assert client.delete("/api/tools/t1").json()["detail"]["referenced_by"] == {"agents": ["a1"]}
    client.post("/api/tenants", json={"id": "acme", "name": "Acme"})
    issue(client)
    assert client.delete("/api/tenants/acme").status_code == 409


# --- MCP tool scopes -----------------------------------------------------------------


def test_mcp_allowed_tools_and_agent_scope(client, platform, monkeypatch):
    client.post("/api/tools", json={"id": "t1", "name": "T", "kind": "mcp", "endpoint": "http://127.0.0.1:9100/mcp"})
    client.post("/api/tools/t1/approval", json={"approved": True, "allowed_tools": ["search"]})
    client.post("/api/agents", json={"id": "with", "name": "With", "tools": ["t1"]})
    client.post("/api/agents", json={"id": "without", "name": "Without"})
    listing = {"jsonrpc": "2.0", "id": "1", "result": {"tools": [{"name": "search"}, {"name": "delete_all"}]}}
    fake_http(monkeypatch, platform, {"http://127.0.0.1:9100": (200, listing)})

    tools = client.post("/api/tools/t1/execute", json={"method": "tools/list", "agent_id": "with"})
    assert [t["name"] for t in tools.json()["rpc"]["result"]["tools"]] == ["search"]
    assert client.post(
        "/api/tools/t1/execute", json={"method": "tools/call", "params": {"name": "delete_all"}}
    ).status_code == 403
    assert client.post(
        "/api/tools/t1/execute", json={"method": "tools/list", "agent_id": "without"}
    ).status_code == 403


# --- Telemetry and settings -----------------------------------------------------------


def test_telemetry_reports_model_metrics(client, platform, monkeypatch):
    add_provider(client, "p1", 9001)
    add_model(client, "m1", "p1")
    fake_http(monkeypatch, platform, {"http://127.0.0.1:9001": OK})
    assert client.post("/api/chat", json={"message": "hi", "model_id": "m1"}).status_code == 200
    snapshot = client.get("/api/telemetry").json()
    assert snapshot["exporter"] in {"local", "azure-monitor"}
    names = {
        metric["name"]
        for resource in snapshot["metrics"]["resource_metrics"]
        for scope in resource["scope_metrics"]
        for metric in scope["metrics"]
    }
    assert {"llm_alpha.model.requests", "llm_alpha.model.latency", "llm_alpha.model.tokens"} <= names


def test_invalid_setting_is_reported(client, monkeypatch):
    monkeypatch.setenv("LLM_ALPHA_BREAKER_FAILURE_THRESHOLD", "0")
    from pydantic import ValidationError

    from llm_alpha_platform.settings import get_settings

    with pytest.raises(ValidationError):
        get_settings()
