import os
import tempfile

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    os.environ["LLM_ALPHA_DB"] = path
    from llm_alpha_platform.app import app

    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_provider_model_route(client):
    assert (
        client.post(
            "/api/providers",
            json={
                "id": "local-test",
                "name": "Local Test",
                "kind": "openai-compatible",
                "base_url": "http://127.0.0.1:1/v1",
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/models",
            json={
                "id": "local:test",
                "name": "test-model",
                "provider_id": "local-test",
                "capabilities": ["chat"],
            },
        ).status_code
        == 200
    )
    route = client.post(
        "/api/route", json={"model_id": "local:test", "prefer_local": True}
    )
    assert route.status_code == 200
    assert route.json()["model_id"] == "local:test"


def test_knowledge_search(client):
    ingest = client.post(
        "/api/knowledge/documents",
        json={
            "id": "doc-1",
            "knowledge_base_id": "kb-main",
            "title": "Local Alpha",
            "content": "LLM_ALPHA provides provider routing and evidence.",
        },
    )
    assert ingest.status_code == 200
    result = client.get(
        "/api/knowledge/search",
        params={"q": "provider routing", "knowledge_base_id": "kb-main"},
    )
    assert result.status_code == 200
    assert len(result.json()) == 1


def test_agent_session_release_evidence(client):
    assert (
        client.post(
            "/api/agents",
            json={
                "id": "test-agent",
                "name": "Test Agent",
                "model_id": "azure:gpt-5-4",
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/sessions",
            json={
                "id": "session-1",
                "agent_id": "test-agent",
                "state": {"step": "ready"},
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/releases",
            params={
                "component_type": "agent",
                "component_id": "test-agent",
                "version": "1",
            },
        ).status_code
        == 200
    )
    assert client.get("/api/evidence").status_code == 200


def test_tool_requires_approval_before_mcp_execution(client):
    assert (
        client.post(
            "/api/tools",
            json={
                "id": "test-mcp",
                "name": "Test MCP",
                "kind": "mcp",
                "endpoint": "http://127.0.0.1:9/mcp",
                "metadata": {"require_approval": True},
            },
        ).status_code
        == 200
    )
    blocked = client.post(
        "/api/tools/test-mcp/execute",
        json={"method": "tools/call", "params": {"name": "ping"}},
    )
    assert blocked.status_code == 403
    approved = client.post(
        "/api/tools/test-mcp/approval",
        json={"approved": True, "approver": "test"},
    )
    assert approved.status_code == 200


def test_postgres_backend_reports_not_configured(client):
    response = client.post("/api/knowledge/postgres/health")
    assert response.status_code == 200
    assert response.json()["status"] in {"not_configured", "adapter_unavailable"}


def test_operator_key_auth(monkeypatch):
    monkeypatch.setenv("LLM_ALPHA_OPERATOR_KEY", "test-secret")
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    os.environ["LLM_ALPHA_DB"] = path
    from llm_alpha_platform.app import app

    with TestClient(app) as test_client:
        assert test_client.get("/health").status_code == 200
        denied = test_client.post(
            "/api/providers",
            json={
                "id": "denied",
                "name": "Denied",
                "kind": "test",
                "base_url": None,
            },
        )
        assert denied.status_code == 401
        allowed = test_client.post(
            "/api/providers",
            headers={"x-llm-alpha-key": "test-secret"},
            json={
                "id": "allowed",
                "name": "Allowed",
                "kind": "test",
                "base_url": None,
            },
        )
        assert allowed.status_code == 200
        reader_denied = test_client.post(
            "/api/providers",
            headers={
                "x-llm-alpha-key": "test-secret",
                "x-llm-alpha-role": "reader",
            },
            json={
                "id": "reader-denied",
                "name": "Reader Denied",
                "kind": "test",
            },
        )
        assert reader_denied.status_code == 403
        reader_route = test_client.post(
            "/api/route",
            headers={
                "x-llm-alpha-key": "test-secret",
                "x-llm-alpha-role": "reader",
            },
            json={"task": "chat"},
        )
        assert reader_route.status_code == 200


@pytest.mark.asyncio
async def test_mcp_server_exposes_read_only_tools():
    from llm_alpha_platform.mcp_server import mcp

    tools = await mcp.list_tools()
    names = {tool.name for tool in tools}
    assert {
        "llm_alpha_health",
        "llm_alpha_list_models",
        "llm_alpha_list_agents",
        "llm_alpha_route_model",
        "llm_alpha_search_knowledge",
    }.issubset(names)


def test_tenant_entitlement_usage(client):
    assert (
        client.post(
            "/api/tenants",
            json={"id": "tenant-1", "name": "Alpha Tenant"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/entitlements",
            json={"id": "ent-1", "tenant_id": "tenant-1", "sku": "pro"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/usage",
            json={
                "id": "usage-1",
                "tenant_id": "tenant-1",
                "component_type": "model",
                "component_id": "azure:gpt-5-4",
                "units": 100,
            },
        ).status_code
        == 200
    )
    assert client.get("/api/metrics").status_code == 200


def test_observability_and_cost_status(client):
    observability = client.get("/api/observability")
    assert observability.status_code == 200
    assert observability.json()["status"] in {"not_configured", "configured"}
    cost = client.post(
        "/api/cost/estimate",
        params={
            "model_id": "azure:gpt-5-4",
            "input_tokens": 1000,
            "output_tokens": 500,
        },
    )
    assert cost.status_code == 200
    assert cost.json()["verified"] is False
