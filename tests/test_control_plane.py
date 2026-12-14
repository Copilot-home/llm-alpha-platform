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
