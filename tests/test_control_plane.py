import json
import os
import tempfile
from contextlib import asynccontextmanager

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
                "kind": "custom",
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
                "kind": "custom",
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
                "kind": "custom",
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


def test_inference_gateway_auth_and_responses_stream(client, monkeypatch):
    import importlib

    platform = importlib.import_module("llm_alpha_platform.app")
    monkeypatch.setenv("LLM_ALPHA_GATEWAY_KEY", "gateway-test-key")
    monkeypatch.setenv(
        "FOUNDRY_PROJECT_ENDPOINT", "https://foundry.example/api/projects/test"
    )

    class FakeEvent:
        type = "response.output_text.delta"

        def model_dump_json(self):
            return '{"type":"response.output_text.delta","delta":"hello"}'

    class FakeResponse:
        def model_dump(self, mode):
            return {"id": "response-test", "output_text": "hello"}

    class FakeResponses:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs["stream"]:

                async def events():
                    yield FakeEvent()

                return events()
            return FakeResponse()

    class FakeClient:
        def __init__(self):
            self.responses = FakeResponses()

    fake_client = FakeClient()

    @asynccontextmanager
    async def openai_client(_provider):
        yield fake_client

    monkeypatch.setattr(platform, "gateway_openai_client", openai_client)

    assert client.get("/v1/models").status_code == 401
    headers = {"Authorization": "Bearer gateway-test-key"}
    nonstream = client.post(
        "/v1/responses",
        headers=headers,
        json={"model": "azure:gpt-5-4", "input": "hello", "store": False},
    )
    assert nonstream.status_code == 200
    assert nonstream.json()["id"] == "response-test"
    assert fake_client.responses.calls[0]["stream"] is False

    response = client.post(
        "/v1/responses",
        headers=headers,
        json={
            "model": "azure:gpt-5-4",
            "input": "hello",
            "store": False,
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert "event: response.output_text.delta" in response.text
    assert (
        'data: {"type":"response.output_text.delta","delta":"hello"}' in response.text
    )
    assert "data: [DONE]" in response.text
    assert fake_client.responses.calls[1]["model"] == "gpt-5-4"

    stored = client.post(
        "/v1/responses",
        headers=headers,
        json={"model": "azure:gpt-5-4", "input": "hello", "store": True},
    )
    assert stored.status_code == 400


def test_inference_gateway_embeddings_requires_registered_capability(
    client, monkeypatch
):
    import importlib

    platform = importlib.import_module("llm_alpha_platform.app")
    monkeypatch.setenv("LLM_ALPHA_GATEWAY_KEY", "gateway-test-key")
    assert (
        client.post(
            "/api/providers",
            json={
                "id": "embedding-provider",
                "name": "Embedding provider",
                "kind": "openai-compatible",
                "base_url": "http://embedding-provider.invalid/v1",
                "metadata": {"auth_mode": "none"},
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/models",
            json={
                "id": "embedding:test",
                "name": "embedding-test",
                "provider_id": "embedding-provider",
                "capabilities": ["embeddings"],
                "metadata": {"model": "embedding-upstream"},
            },
        ).status_code
        == 200
    )

    class FakeEmbeddings:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            return type(
                "EmbeddingResponse",
                (),
                {
                    "model_dump": lambda self, mode: {
                        "data": [{"embedding": [0.1, 0.2]}]
                    }
                },
            )()

    class FakeClient:
        def __init__(self):
            self.embeddings = FakeEmbeddings()

    fake_client = FakeClient()

    @asynccontextmanager
    async def openai_client(_provider):
        yield fake_client

    monkeypatch.setattr(platform, "gateway_openai_client", openai_client)
    response = client.post(
        "/v1/embeddings",
        headers={"Authorization": "Bearer gateway-test-key"},
        json={"model": "embedding-test", "input": "hello"},
    )
    assert response.status_code == 200
    assert response.json()["data"][0]["embedding"] == [0.1, 0.2]
    assert fake_client.embeddings.calls[0]["model"] == "embedding-upstream"

    unsupported = client.post(
        "/v1/embeddings",
        headers={"Authorization": "Bearer gateway-test-key"},
        json={"model": "azure:gpt-5-4", "input": "hello"},
    )
    assert unsupported.status_code == 409


# --- Regression tests: validation, security fixes, incident tracking ---------


def test_duplicate_id_returns_conflict(client):
    body = {"id": "dup", "name": "Dup", "kind": "openai-compatible"}
    assert client.post("/api/providers", json=body).status_code == 200
    duplicate = client.post("/api/providers", json=body)
    assert duplicate.status_code == 409
    assert "already exists" in duplicate.json()["detail"]


def test_tool_cannot_be_registered_pre_approved(client):
    assert (
        client.post(
            "/api/tools",
            json={
                "id": "sneaky",
                "name": "Sneaky",
                "kind": "mcp",
                "endpoint": "http://127.0.0.1:9/mcp",
                "metadata": {
                    "approval": {"approved": True},
                    "require_approval": False,
                },
            },
        ).status_code
        == 200
    )
    blocked = client.post("/api/tools/sneaky/execute", json={})
    assert blocked.status_code == 403


def test_tool_endpoint_must_be_http(client):
    response = client.post(
        "/api/tools",
        json={"id": "bad", "name": "Bad", "kind": "mcp", "endpoint": "file:///etc"},
    )
    assert response.status_code == 422


def test_knowledge_search_handles_special_characters(client):
    client.post(
        "/api/knowledge/documents",
        json={
            "id": "doc-gpt",
            "knowledge_base_id": "kb-special",
            "title": "Models",
            "content": "gpt-5 handles routing",
        },
    )
    for query in ['"', "gpt-5", "AND OR NOT", "(*)", ""]:
        assert client.get("/api/knowledge/search", params={"q": query}).status_code == 200
    hits = client.get("/api/knowledge/search", params={"q": "gpt-5"}).json()
    assert [hit["id"] for hit in hits] == ["doc-gpt"]


def test_knowledge_base_filter_applies_before_limit(client):
    client.post(
        "/api/knowledge/documents",
        json={
            "id": "target",
            "knowledge_base_id": "kb-target",
            "title": "beacon",
            "content": "beacon",
        },
    )
    for index in range(5):
        client.post(
            "/api/knowledge/documents",
            json={
                "id": f"noise-{index}",
                "knowledge_base_id": "kb-noise",
                "title": "beacon beacon",
                "content": "beacon beacon beacon",
            },
        )
    hits = client.get(
        "/api/knowledge/search",
        params={"q": "beacon", "knowledge_base_id": "kb-target", "limit": 2},
    ).json()
    assert [hit["id"] for hit in hits] == ["target"]


def test_tests_get_an_isolated_database(client):
    # Each fixture points LLM_ALPHA_DB at a fresh file; nothing from other tests.
    assert client.get("/api/tools").json() == []


def test_failed_tool_opens_incident_and_health_degrades(client):
    client.post(
        "/api/tools",
        json={
            "id": "down-tool",
            "name": "Down",
            "kind": "mcp",
            "endpoint": "http://127.0.0.1:9/mcp",
        },
    )
    client.post("/api/tools/down-tool/approval", json={"approved": True})
    for _ in range(2):
        assert client.post("/api/tools/down-tool/execute", json={}).status_code == 502

    open_incidents = client.get("/api/incidents").json()
    assert len(open_incidents) == 1
    incident = open_incidents[0]
    assert (incident["component_type"], incident["component_id"]) == (
        "tool",
        "down-tool",
    )
    assert incident["occurrences"] == 2

    health = client.get("/health").json()
    assert health["status"] == "degraded"
    assert health["open_incidents"] == 1
    summary = client.get("/api/incidents/summary").json()
    assert summary["components_needing_attention"][0]["component_id"] == "down-tool"

    resolved = client.post(
        f"/api/incidents/{incident['id']}/resolve",
        json={"resolution": "endpoint restarted", "resolved_by": "test"},
    )
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "resolved"
    assert client.get("/health").json()["status"] == "healthy"


def test_provider_incident_resolves_automatically_on_recovery(client, monkeypatch):
    import importlib

    platform = importlib.import_module("llm_alpha_platform.app")
    client.post(
        "/api/providers",
        json={
            "id": "flaky",
            "name": "Flaky",
            "kind": "openai-compatible",
            "base_url": "http://127.0.0.1:9/v1",
        },
    )
    assert client.post("/api/providers/flaky/health").json()["status"] == "unreachable"
    assert client.get("/api/incidents", params={"component_type": "provider"}).json()

    class Healthy:
        status_code = 200

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url):
            return Healthy()

    monkeypatch.setattr(platform.httpx, "AsyncClient", FakeClient)
    assert client.post("/api/providers/flaky/health").json()["status"] == "reachable"
    assert client.get("/api/incidents", params={"component_type": "provider"}).json() == []
    history = client.get(
        "/api/incidents", params={"status": "all", "component_type": "provider"}
    ).json()
    assert history[0]["resolution"].startswith("auto")


def test_gateway_misconfiguration_opens_provider_incident(client, monkeypatch):
    monkeypatch.setenv("LLM_ALPHA_GATEWAY_KEY", "gateway-test-key")
    monkeypatch.delenv("FOUNDRY_PROJECT_ENDPOINT", raising=False)
    response = client.post(
        "/v1/responses",
        headers={"Authorization": "Bearer gateway-test-key"},
        json={"model": "azure:gpt-5-4", "input": "hello"},
    )
    assert response.status_code == 503
    incident = client.get("/api/incidents").json()[0]
    assert incident["component_type"] == "provider"
    assert incident["component_id"] == "azure-foundry"
    assert incident["kind"] == "configuration"


def test_unhandled_error_is_recorded_as_incident(client, monkeypatch):
    import importlib

    platform = importlib.import_module("llm_alpha_platform.app")

    def broken(_payload):
        raise ZeroDivisionError("boom")

    monkeypatch.setattr(platform, "route_model", broken)
    with TestClient(platform.app, raise_server_exceptions=False) as raw:
        response = raw.post("/api/chat", json={"message": "hi"})
        assert response.status_code == 500
        assert response.json()["incident_id"]
        incident = raw.get("/api/incidents").json()[0]
        assert incident["component_type"] == "endpoint"
        assert incident["component_id"] == "POST /api/chat"
        assert incident["severity"] == "critical"
        assert "boom" not in json.dumps(incident)


def test_schema_migrations_are_applied(client):
    import importlib

    platform = importlib.import_module("llm_alpha_platform.app")
    from llm_alpha_platform.store import MIGRATIONS

    assert platform.store.schema_version == len(MIGRATIONS)


# --- Regression tests from the full functional QA pass ------------------------


def add_provider(client, provider_id, base_url, **metadata):
    response = client.post(
        "/api/providers",
        json={
            "id": provider_id,
            "name": provider_id,
            "kind": "openai-compatible",
            "base_url": base_url,
            "metadata": {"auth_mode": "none", **metadata},
        },
    )
    assert response.status_code == 200, response.text


def add_model(client, model_id, provider_id, capabilities, **extra):
    response = client.post(
        "/api/models",
        json={
            "id": model_id,
            "name": model_id,
            "provider_id": provider_id,
            "capabilities": capabilities,
            **extra,
        },
    )
    assert response.status_code == 200, response.text


def test_route_requires_the_task_capability(client):
    phi = client.post(
        "/api/route", json={"task": "tool_calling", "model_id": "azure:phi-4"}
    )
    assert phi.status_code == 404
    picked = client.post("/api/route", json={"task": "tool_calling"}).json()
    assert picked["model_id"] == "azure:gpt-5-4"
    assert client.post("/api/route", json={"task": "make-coffee"}).status_code == 422


def test_route_privacy_private_only_uses_local_or_private_providers(client):
    assert client.post("/api/route", json={"privacy": "private"}).status_code == 404
    add_provider(client, "local", "http://127.0.0.1:11434/v1")
    add_model(client, "local:chat", "local", ["chat"])
    routed = client.post("/api/route", json={"privacy": "private"}).json()
    assert routed["provider_id"] == "local"
    add_provider(client, "vault", "https://vault.example/v1", private=True)
    add_model(client, "vault:chat", "vault", ["chat"])
    allowed = client.post(
        "/api/route", json={"privacy": "private", "provider_id": "vault"}
    )
    assert allowed.status_code == 200


def test_unhealthy_provider_is_retried_after_cooldown(client, monkeypatch):
    add_provider(client, "flaky", "http://127.0.0.1:9/v1")
    add_model(client, "flaky:chat", "flaky", ["chat"])
    assert client.post("/api/providers/flaky/health").json()["status"] == "unreachable"
    monkeypatch.setenv("LLM_ALPHA_PROVIDER_RETRY_SECONDS", "3600")
    assert (
        client.post("/api/route", json={"model_id": "flaky:chat"}).status_code == 404
    )
    monkeypatch.setenv("LLM_ALPHA_PROVIDER_RETRY_SECONDS", "0")
    retried = client.post("/api/route", json={"model_id": "flaky:chat"})
    assert retried.status_code == 200
    assert retried.json()["reason"] == "retrying provider after cooldown"


def test_successful_call_marks_provider_recovered(client, monkeypatch):
    import importlib

    platform = importlib.import_module("llm_alpha_platform.app")
    add_provider(client, "flaky", "http://127.0.0.1:9/v1")
    add_model(client, "flaky:chat", "flaky", ["chat"])
    client.post("/api/providers/flaky/health")
    assert client.get("/api/incidents", params={"component_type": "provider"}).json()

    class Reply:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, *args, **kwargs):
            return Reply()

    monkeypatch.setattr(platform.httpx, "AsyncClient", FakeClient)
    monkeypatch.setenv("LLM_ALPHA_PROVIDER_RETRY_SECONDS", "0")
    chat = client.post("/api/chat", json={"message": "hi", "model_id": "flaky:chat"})
    assert chat.status_code == 200
    provider = [p for p in client.get("/api/providers").json() if p["id"] == "flaky"]
    assert provider[0]["status"] == "reachable"
    assert client.get("/api/incidents", params={"component_type": "provider"}).json() == []


@pytest.mark.asyncio
async def test_background_recheck_recovers_providers(client, monkeypatch):
    import importlib

    platform = importlib.import_module("llm_alpha_platform.app")
    add_provider(client, "flaky", "http://127.0.0.1:9/v1")
    client.post("/api/providers/flaky/health")

    class Healthy:
        status_code = 200

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url):
            return Healthy()

    monkeypatch.setattr(platform.httpx, "AsyncClient", FakeClient)
    results = await platform.recheck_unhealthy_providers()
    assert [r["status"] for r in results] == ["reachable"]
    assert client.get("/api/incidents").json() == []


def test_vietnamese_and_prefix_search(client):
    client.post(
        "/api/knowledge/documents",
        json={
            "id": "vi",
            "knowledge_base_id": "kb",
            "title": "Hướng dẫn triển khai",
            "content": "Cài đặt đường dẫn bằng Docker",
        },
    )
    for query in ["trien khai", "triển khai", "duong dan", "cai dat", "dock"]:
        hits = client.get("/api/knowledge/search", params={"q": query}).json()
        assert [hit["id"] for hit in hits] == ["vi"], query
        assert hits[0]["title"] == "Hướng dẫn triển khai"


def test_fts_migration_reindexes_existing_documents(tmp_path):
    import sqlite3

    from llm_alpha_platform.store import MIGRATIONS, SCHEMA, Store

    path = tmp_path / "old.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        SCHEMA.replace(', tokenize="unicode61 remove_diacritics 2"', "")
    )
    connection.execute(
        "INSERT INTO knowledge_documents VALUES('d','kb','Triển khai','nội dung','{}','now')"
    )
    connection.execute(
        "INSERT INTO knowledge_fts(title,content,document_id) VALUES('Triển khai','nội dung','d')"
    )
    connection.execute("PRAGMA user_version=2")
    connection.commit()
    connection.close()

    store = Store(path)
    assert store.schema_version == len(MIGRATIONS)
    with store.connect() as conn:
        hits = conn.execute(
            "SELECT document_id FROM knowledge_fts WHERE knowledge_fts MATCH '\"trien\"'"
        ).fetchall()
    assert [row[0] for row in hits] == ["d"]


def test_role_comes_from_key_and_header_can_only_lower_it(monkeypatch):
    monkeypatch.setenv("LLM_ALPHA_OPERATOR_KEY", "op")
    monkeypatch.setenv("LLM_ALPHA_AUDITOR_KEY", "aud")
    monkeypatch.setenv("LLM_ALPHA_READER_KEY", "read")
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    os.environ["LLM_ALPHA_DB"] = path
    from llm_alpha_platform.app import app

    tenant = {"id": "t", "name": "t"}
    with TestClient(app) as c:
        def h(key, role=None):
            headers = {"x-llm-alpha-key": key}
            if role:
                headers["x-llm-alpha-role"] = role
            return headers

        # A reader or auditor key cannot claim operator through the header.
        assert c.post("/api/tenants", headers=h("read", "operator"), json=tenant).status_code == 403
        assert c.post("/api/tenants", headers=h("aud", "operator"), json=tenant).status_code == 403
        assert c.post("/api/tenants", headers=h("aud"), json=tenant).status_code == 403
        assert c.get("/api/evidence", headers=h("aud")).status_code == 200
        assert c.get("/api/evidence", headers=h("read")).status_code == 403
        assert c.get("/api/models", headers=h("read")).status_code == 200
        assert c.post("/api/route", headers=h("read"), json={}).status_code == 200
        # An operator key may lower itself.
        assert c.post("/api/tenants", headers=h("op", "reader"), json=tenant).status_code == 403
        assert c.post("/api/tenants", headers=h("op"), json=tenant).status_code == 200
        assert c.get("/api/models", headers=h("op", "admin")).status_code == 403
        assert c.get("/api/models", headers=h("nope")).status_code == 401


def test_references_must_exist(client):
    assert client.post(
        "/api/agents", json={"id": "a", "name": "a", "model_id": "missing"}
    ).status_code == 404
    assert client.post(
        "/api/agents", json={"id": "a", "name": "a", "tools": ["missing"]}
    ).status_code == 404
    assert client.post(
        "/api/sessions", json={"id": "s", "agent_id": "missing"}
    ).status_code == 404
    assert client.post(
        "/api/releases",
        params={"component_type": "agent", "component_id": "missing", "version": "1"},
    ).status_code == 404
    assert client.post(
        "/api/releases",
        params={"component_type": "spaceship", "component_id": "x", "version": "1"},
    ).status_code == 422


@pytest.mark.parametrize(
    "path,body",
    [
        ("/api/providers", {"id": "p", "name": "p", "kind": "weird"}),
        ("/api/providers", {"id": "p", "name": "p", "kind": "custom", "base_url": "nope"}),
        ("/api/providers", {"id": "a/b", "name": "p", "kind": "custom"}),
        ("/api/models", {"id": "m", "name": "m", "provider_id": "azure-foundry", "cost_per_1k": {"input": "abc"}}),
        ("/api/models", {"id": "m", "name": "m", "provider_id": "azure-foundry", "context_window": -5}),
        ("/api/models", {"id": "m", "name": "m", "provider_id": "azure-foundry", "capabilities": ["telepathy"]}),
        ("/api/usage", {"id": "u", "component_type": "model", "units": -1}),
        ("/api/entitlements", {"id": "e", "tenant_id": "t", "sku": "pro", "expires_at": "not-a-date"}),
        ("/api/chat", {"message": ""}),
        ("/api/knowledge/documents", {"id": "d", "knowledge_base_id": "k", "title": "t", "content": ""}),
    ],
)
def test_invalid_input_is_rejected(client, path, body):
    assert client.post(path, json=body).status_code == 422


def test_cost_estimate_uses_validated_cost_map(client):
    add_model(
        client,
        "priced",
        "azure-foundry",
        ["chat"],
        cost_per_1k={"input": 0.5, "output": 1.5, "currency": "USD"},
    )
    cost = client.post(
        "/api/cost/estimate",
        params={"model_id": "priced", "input_tokens": 1000, "output_tokens": 2000},
    ).json()
    assert cost["estimated_cost"] == 3.5
    assert cost["currency"] == "USD"


def test_incident_api_status_codes(client):
    assert client.get("/api/incidents", params={"status": "weird"}).status_code == 422
    client.post(
        "/api/tools",
        json={"id": "down", "name": "d", "kind": "mcp", "endpoint": "http://127.0.0.1:9/mcp"},
    )
    client.post("/api/tools/down/approval", json={"approved": True})
    client.post("/api/tools/down/execute", json={})
    incident = client.get("/api/incidents").json()[0]
    url = f"/api/incidents/{incident['id']}/resolve"
    assert client.post(url, json={"resolution": "fixed"}).status_code == 200
    assert client.post(url, json={"resolution": "again"}).status_code == 409
    resolved = client.get("/api/incidents", params={"status": "resolved"}).json()
    assert resolved[0]["resolution"] == "operator: fixed"


def test_evidence_can_be_filtered(client):
    client.post("/api/tenants", json={"id": "t1", "name": "one"})
    client.post("/api/tenants", json={"id": "t2", "name": "two"})
    rows = client.get(
        "/api/evidence", params={"component_type": "tenant", "component_id": "t2"}
    ).json()
    assert [(r["action"], r["component_id"]) for r in rows] == [("tenant.register", "t2")]


def test_mcp_sse_reply_is_decoded():
    import httpx

    from llm_alpha_platform.app import parse_mcp_response

    body = (
        'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
        'event: message\ndata: {"jsonrpc":"2.0","id":"1","result":{"ok":true}}\n\n'
    )
    response = httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
    assert parse_mcp_response(response)["result"] == {"ok": True}
    plain = httpx.Response(200, text="not json")
    assert parse_mcp_response(plain) == {"body": "not json"}


# --- Regression tests from the component trace --------------------------------


def test_missing_package_is_a_dependency_incident_not_credential(client, monkeypatch):
    import importlib

    platform = importlib.import_module("llm_alpha_platform.app")

    def no_aiohttp():
        raise ImportError("aiohttp package is not installed")

    monkeypatch.setattr(platform, "azure_credential", no_aiohttp)
    response = client.post("/api/chat", json={"message": "hi", "model_id": "azure:gpt-5-4"})
    assert response.status_code == 503
    kinds = {(i["kind"], i["severity"]) for i in client.get("/api/incidents").json()}
    assert kinds == {("dependency", "critical")}


def test_gateway_auth_failure_is_a_provider_credential_incident(client, monkeypatch):
    import importlib

    from azure.core.exceptions import ClientAuthenticationError

    platform = importlib.import_module("llm_alpha_platform.app")
    monkeypatch.setenv("LLM_ALPHA_GATEWAY_KEY", "gw")
    monkeypatch.setenv("FOUNDRY_PROJECT_ENDPOINT", "https://foundry.example/api/projects/p")

    class Responses:
        async def create(self, **kwargs):
            raise ClientAuthenticationError("no credential")

    @asynccontextmanager
    async def openai_client(_provider):
        yield type("C", (), {"responses": Responses()})()

    monkeypatch.setattr(platform, "gateway_openai_client", openai_client)
    response = client.post(
        "/v1/responses",
        headers={"Authorization": "Bearer gw"},
        json={"model": "azure:gpt-5-4", "input": "x"},
    )
    assert response.status_code == 502
    incident = client.get("/api/incidents").json()[0]
    assert (incident["component_type"], incident["component_id"], incident["kind"]) == (
        "provider",
        "azure-foundry",
        "credential",
    )


@pytest.mark.asyncio
async def test_health_loop_prunes_evidence(client, monkeypatch):
    import asyncio
    import importlib

    platform = importlib.import_module("llm_alpha_platform.app")
    for index in range(5):
        client.post("/api/tenants", json={"id": f"t{index}", "name": "t"})
    monkeypatch.setenv("LLM_ALPHA_EVIDENCE_MAX_ROWS", "2")
    task = asyncio.create_task(platform.provider_health_loop(0.01))
    await asyncio.sleep(0.2)
    task.cancel()
    with platform.store.connect() as connection:
        assert connection.execute("SELECT count(*) FROM evidence").fetchone()[0] <= 2


def test_cli_reports_unreachable_server(monkeypatch, capsys):
    from llm_alpha_platform import cli

    monkeypatch.setenv("LLM_ALPHA_URL", "http://127.0.0.1:9")
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert "cannot reach" in capsys.readouterr().err
