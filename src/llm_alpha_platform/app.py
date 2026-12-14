import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .models import (
    AgentCreate,
    ChatRequest,
    EntitlementCreate,
    KnowledgeDocumentCreate,
    MCPExecuteRequest,
    ModelCreate,
    ProviderCreate,
    RouteRequest,
    SessionCreate,
    TenantCreate,
    ToolApproval,
    ToolCreate,
    UsageCreate,
)
from .store import Store


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def row_dict(row):
    return dict(row) if row else None


DB_PATH = Path(__import__("os").environ.get("LLM_ALPHA_DB", "data/llm_alpha.db"))
store = Store(DB_PATH)


def evidence(
    action: str,
    component_type: str | None,
    component_id: str | None,
    result: str,
    details=None,
):
    with store.connect() as connection:
        connection.execute(
            "INSERT INTO evidence(id,action,component_type,component_id,result,details,created_at) VALUES(?,?,?,?,?,?,?)",
            (
                str(uuid.uuid4()),
                action,
                component_type,
                component_id,
                result,
                json.dumps(details or {}),
                utcnow(),
            ),
        )


async def seed_defaults():
    now = utcnow()
    appinsights_connection = os.environ.get("APPLICATIONINSIGHTS_CONNECTION_STRING")
    if appinsights_connection:
        try:
            from azure.monitor.opentelemetry import configure_azure_monitor

            configure_azure_monitor(connection_string=appinsights_connection)
        except (ImportError, RuntimeError, ValueError) as exc:
            evidence(
                "observability.configure",
                "platform",
                "llm-alpha",
                "failure",
                {"error": type(exc).__name__},
            )
        else:
            evidence(
                "observability.configure",
                "platform",
                "llm-alpha",
                "success",
                {"exporter": "azure-monitor"},
            )
    with store.connect() as connection:
        if not connection.execute("SELECT 1 FROM providers LIMIT 1").fetchone():
            connection.execute(
                "INSERT INTO providers(id,name,kind,base_url,enabled,status,metadata,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    "azure-foundry",
                    "Microsoft Foundry",
                    "azure-foundry",
                    "https://alpha-llm-resource.services.ai.azure.com",
                    1,
                    "historically_verified",
                    json.dumps(
                        {
                            "project": "alpha-llm-resource/alpha-llm",
                            "agent": "alpha-super-copilot-router",
                            "agent_version": "1",
                        }
                    ),
                    now,
                    now,
                ),
            )
            connection.execute(
                "INSERT INTO models(id,name,provider_id,capabilities,context_window,enabled,status,metadata,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    "azure:gpt-5-4",
                    "gpt-5.4",
                    "azure-foundry",
                    json.dumps(["chat", "streaming", "tool_calling"]),
                    128000,
                    1,
                    "historically_verified",
                    json.dumps({"deployment": "gpt-5-4"}),
                    now,
                    now,
                ),
            )
            connection.execute(
                "INSERT INTO models(id,name,provider_id,capabilities,context_window,enabled,status,metadata,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    "azure:phi-4",
                    "Phi-4",
                    "azure-foundry",
                    json.dumps(["chat", "streaming"]),
                    128000,
                    1,
                    "historically_verified",
                    json.dumps({"deployment": "Phi-4"}),
                    now,
                    now,
                ),
            )
            connection.execute(
                "INSERT INTO agents(id,name,version,status,model_id,instructions,tools,metadata,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    "alpha-super-copilot-router",
                    "Alpha Super Copilot",
                    "1",
                    "active",
                    "azure:gpt-5-4",
                    "Private engineering and AI operations assistant.",
                    "[]",
                    json.dumps({"protocol": "invocations", "deployed": True}),
                    now,
                    now,
                ),
            )
    evidence(
        "platform_startup", "platform", "llm-alpha", "success", {"db": str(DB_PATH)}
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await seed_defaults()
    yield


app = FastAPI(title="LLM_ALPHA Control Plane", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def operator_api_auth(request: Request, call_next):
    operator_key = os.environ.get("LLM_ALPHA_OPERATOR_KEY")
    if operator_key and request.url.path.startswith("/api/"):
        supplied_key = request.headers.get("x-llm-alpha-key")
        if supplied_key != operator_key:
            evidence(
                "auth.denied",
                "http",
                request.url.path,
                "denied",
                {
                    "method": request.method,
                    "client": request.client.host if request.client else None,
                },
            )
            return JSONResponse(
                status_code=401,
                content={"detail": "Operator API key required"},
            )
        role = request.headers.get("x-llm-alpha-role", "operator")
        if role not in {"operator", "auditor", "reader"}:
            return JSONResponse(
                status_code=403,
                content={"detail": "Unknown LLM_ALPHA role"},
            )
        read_only_post_paths = {
            "/api/route",
            "/api/cost/estimate",
            "/api/knowledge/postgres/health",
        }
        if (
            role == "reader"
            and request.method not in {"GET", "HEAD"}
            and request.url.path not in read_only_post_paths
        ):
            evidence(
                "auth.denied",
                "http",
                request.url.path,
                "denied",
                {"method": request.method, "role": role},
            )
            return JSONResponse(
                status_code=403,
                content={"detail": "Reader role is read-only"},
            )
    return await call_next(request)


@app.get("/health")
def health():
    with store.connect() as connection:
        provider_count = connection.execute(
            "SELECT COUNT(*) FROM providers"
        ).fetchone()[0]
        model_count = connection.execute("SELECT COUNT(*) FROM models").fetchone()[0]
        agent_count = connection.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
    return {
        "status": "healthy",
        "providers": provider_count,
        "models": model_count,
        "agents": agent_count,
    }


@app.get("/api/metrics")
def metrics():
    with store.connect() as connection:
        provider_status = [
            row_dict(row)
            for row in connection.execute(
                "SELECT status,COUNT(*) AS count FROM providers GROUP BY status"
            )
        ]
        evidence_result = [
            row_dict(row)
            for row in connection.execute(
                "SELECT result,COUNT(*) AS count FROM evidence GROUP BY result"
            )
        ]
        totals = {
            "providers": connection.execute(
                "SELECT COUNT(*) FROM providers"
            ).fetchone()[0],
            "models": connection.execute("SELECT COUNT(*) FROM models").fetchone()[0],
            "agents": connection.execute("SELECT COUNT(*) FROM agents").fetchone()[0],
            "tools": connection.execute("SELECT COUNT(*) FROM tools").fetchone()[0],
            "sessions": connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[
                0
            ],
            "documents": connection.execute(
                "SELECT COUNT(*) FROM knowledge_documents"
            ).fetchone()[0],
            "evidence": connection.execute("SELECT COUNT(*) FROM evidence").fetchone()[
                0
            ],
            "releases": connection.execute("SELECT COUNT(*) FROM releases").fetchone()[
                0
            ],
        }
    evidence("metrics.read", "platform", "llm-alpha", "success", totals)
    return {
        "totals": totals,
        "provider_status": provider_status,
        "evidence_result": evidence_result,
    }


@app.get("/api/observability")
def observability_status():
    connection_string = os.environ.get("APPLICATIONINSIGHTS_CONNECTION_STRING")
    return {
        "azure_monitor_configured": bool(connection_string),
        "verified": False,
        "status": "configured" if connection_string else "not_configured",
    }


@app.post("/api/cost/estimate")
def cost_estimate(model_id: str, input_tokens: int = 0, output_tokens: int = 0):
    input_tokens = max(0, input_tokens)
    output_tokens = max(0, output_tokens)
    with store.connect() as connection:
        model = connection.execute(
            "SELECT * FROM models WHERE id=?", (model_id,)
        ).fetchone()
    if not model:
        raise HTTPException(404, "Model not found")
    cost_per_1k = json.loads(model["cost_per_1k"] or "{}")
    input_rate = float(cost_per_1k.get("input", 0))
    output_rate = float(cost_per_1k.get("output", 0))
    estimate = {
        "model_id": model_id,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost": round(
            (input_tokens / 1000) * input_rate + (output_tokens / 1000) * output_rate,
            6,
        ),
        "currency": cost_per_1k.get("currency", "configured_currency"),
        "verified": bool(cost_per_1k),
    }
    evidence(
        "cost.estimate",
        "model",
        model_id,
        "success",
        {"verified": estimate["verified"], "tokens": input_tokens + output_tokens},
    )
    return estimate


@app.get("/api/knowledge/backends")
def knowledge_backends():
    postgres_configured = bool(os.environ.get("LLM_ALPHA_POSTGRES_DSN"))
    return {
        "sqlite_fts": {"configured": True, "verified": True},
        "postgresql_pgvector": {
            "configured": postgres_configured,
            "verified": False,
        },
    }


@app.post("/api/knowledge/postgres/health")
async def postgres_knowledge_health():
    dsn = os.environ.get("LLM_ALPHA_POSTGRES_DSN")
    if not dsn:
        evidence(
            "knowledge.postgres.health",
            "knowledge_backend",
            "postgresql",
            "not_configured",
            {},
        )
        return {
            "configured": False,
            "verified": False,
            "status": "not_configured",
        }
    try:
        import asyncpg
    except ImportError as exc:
        return {
            "configured": True,
            "verified": False,
            "status": "adapter_unavailable",
            "error": type(exc).__name__,
        }
    try:
        connection = await asyncpg.connect(dsn=dsn, timeout=5)
        try:
            server_version = await connection.fetchval("SHOW server_version")
            pgvector = await connection.fetchval(
                "SELECT EXISTS(SELECT 1 FROM pg_available_extensions WHERE name='vector')"
            )
            pgvector_installed = await connection.fetchval(
                "SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname='vector')"
            )
        finally:
            await connection.close()
    except (asyncpg.PostgresError, OSError) as exc:
        evidence(
            "knowledge.postgres.health",
            "knowledge_backend",
            "postgresql",
            "unreachable",
            {"error": type(exc).__name__},
        )
        return {
            "configured": True,
            "verified": False,
            "status": "unreachable",
            "error": type(exc).__name__,
        }

    evidence(
        "knowledge.postgres.health",
        "knowledge_backend",
        "postgresql",
        "success",
        {
            "server_version": server_version,
            "pgvector_available": pgvector,
            "pgvector_installed": pgvector_installed,
        },
    )
    return {
        "configured": True,
        "verified": True,
        "status": "healthy",
        "server_version": server_version,
        "pgvector_available": pgvector,
        "pgvector_installed": pgvector_installed,
    }


@app.post("/api/providers")
def create_provider(payload: ProviderCreate):
    now = utcnow()
    with store.connect() as connection:
        connection.execute(
            "INSERT INTO providers(id,name,kind,base_url,enabled,status,metadata,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (
                payload.id,
                payload.name,
                payload.kind,
                payload.base_url,
                int(payload.enabled),
                "unknown",
                json.dumps(payload.metadata),
                now,
                now,
            ),
        )
    evidence(
        "provider.register", "provider", payload.id, "success", {"kind": payload.kind}
    )
    return {"id": payload.id, "status": "unknown"}


@app.get("/api/providers")
def list_providers():
    with store.connect() as connection:
        return [
            row_dict(row)
            for row in connection.execute("SELECT * FROM providers ORDER BY name")
        ]


@app.post("/api/providers/{provider_id}/health")
async def provider_health(provider_id: str):
    with store.connect() as connection:
        provider = connection.execute(
            "SELECT * FROM providers WHERE id=?", (provider_id,)
        ).fetchone()
    if not provider:
        raise HTTPException(404, "Provider not found")
    base_url = provider["base_url"]
    status = "unknown"
    latency_ms = None
    error = None
    if base_url:
        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(base_url)
                if response.status_code in (401, 403):
                    status = "auth_required"
                elif response.status_code < 500:
                    status = "reachable"
                else:
                    status = "degraded"
        except (httpx.HTTPError, OSError) as exc:
            status = "unreachable"
            error = type(exc).__name__
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
    with store.connect() as connection:
        connection.execute(
            "UPDATE providers SET status=?,updated_at=? WHERE id=?",
            (status, utcnow(), provider_id),
        )
    evidence(
        "provider.health_check",
        "provider",
        provider_id,
        status,
        {"latency_ms": latency_ms, "error": error},
    )
    return {
        "provider_id": provider_id,
        "status": status,
        "latency_ms": latency_ms,
        "error": error,
    }


@app.post("/api/models")
def create_model(payload: ModelCreate):
    now = utcnow()
    with store.connect() as connection:
        if not connection.execute(
            "SELECT 1 FROM providers WHERE id=?", (payload.provider_id,)
        ).fetchone():
            raise HTTPException(404, "Provider not found")
        connection.execute(
            "INSERT INTO models(id,name,provider_id,capabilities,context_window,cost_per_1k,enabled,status,metadata,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                payload.id,
                payload.name,
                payload.provider_id,
                json.dumps(payload.capabilities),
                payload.context_window,
                json.dumps(payload.cost_per_1k) if payload.cost_per_1k else None,
                int(payload.enabled),
                "registered",
                json.dumps(payload.metadata),
                now,
                now,
            ),
        )
    evidence(
        "model.register",
        "model",
        payload.id,
        "success",
        {"provider_id": payload.provider_id},
    )
    return {"id": payload.id, "status": "registered"}


@app.get("/api/models")
def list_models():
    with store.connect() as connection:
        return [
            row_dict(row)
            for row in connection.execute("SELECT * FROM models ORDER BY name")
        ]


@app.post("/api/route")
def route_model(payload: RouteRequest):
    with store.connect() as connection:
        rows = connection.execute(
            "SELECT m.*,p.kind,p.status AS provider_status FROM models m JOIN providers p ON p.id=m.provider_id "
            "WHERE m.enabled=1 AND p.enabled=1",
            (),
        ).fetchall()
    candidates = [
        row for row in rows if row["provider_status"] not in ("unreachable", "degraded")
    ]
    if payload.model_id:
        candidates = [row for row in candidates if row["id"] == payload.model_id]
    if payload.provider_id:
        candidates = [
            row for row in candidates if row["provider_id"] == payload.provider_id
        ]
    if payload.max_context_window:
        candidates = [
            row
            for row in candidates
            if not row["context_window"]
            or row["context_window"] >= payload.max_context_window
        ]
    if payload.prefer_local:
        candidates.sort(key=lambda row: 0 if row["kind"] != "azure-foundry" else 1)
    if not candidates:
        evidence(
            "model.route", "model", payload.model_id, "no_route", payload.model_dump()
        )
        raise HTTPException(404, "No eligible model")
    selected = candidates[0]
    evidence("model.route", "model", selected["id"], "success", payload.model_dump())
    return {
        "model_id": selected["id"],
        "provider_id": selected["provider_id"],
        "reason": "eligible and configured",
    }


@app.post("/api/chat")
async def chat(payload: ChatRequest):
    route = route_model(RouteRequest(model_id=payload.model_id, task="chat"))
    with store.connect() as connection:
        model = connection.execute(
            "SELECT * FROM models WHERE id=?", (route["model_id"],)
        ).fetchone()
        provider = connection.execute(
            "SELECT * FROM providers WHERE id=?", (route["provider_id"],)
        ).fetchone()
    if not model or not provider:
        raise HTTPException(404, "Selected model or provider disappeared")

    provider_metadata = json.loads(provider["metadata"] or "{}")
    model_metadata = json.loads(model["metadata"] or "{}")
    started = time.perf_counter()
    result = None
    error = None

    try:
        if provider["kind"] == "azure-foundry":
            endpoint = provider_metadata.get("agent_endpoint")
            if not endpoint:
                endpoint = "https://alpha-llm-resource.services.ai.azure.com/api/projects/alpha-llm/agents/alpha-super-copilot-router/endpoint/protocols/invocations?api-version=v1"
            try:
                from azure.identity import DefaultAzureCredential

                token = (
                    DefaultAzureCredential()
                    .get_token("https://ai.azure.com/.default")
                    .token
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Azure credential unavailable: {type(exc).__name__}"
                ) from exc
            async with httpx.AsyncClient(timeout=60) as client:
                response = await client.post(
                    f"{endpoint}&agent_session_id={payload.session_id}"
                    if "?" in endpoint and "agent_session_id" not in endpoint
                    else f"{endpoint}?agent_session_id={payload.session_id}",
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                    },
                    json={"message": payload.message, "model": route["model_id"]},
                )
                response.raise_for_status()
                result = {"protocol": "invocations", "body": response.text}
        else:
            base_url = provider["base_url"]
            if not base_url:
                raise RuntimeError("Provider base_url is not configured")
            api_key_env = provider_metadata.get("api_key_env", "OPENAI_API_KEY")
            api_key = __import__("os").environ.get(api_key_env)
            if not api_key:
                raise RuntimeError(
                    f"Missing runtime environment variable: {api_key_env}"
                )
            async with httpx.AsyncClient(timeout=60) as client:
                response = await client.post(
                    f"{base_url.rstrip('/')}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model_metadata.get("model", model["name"]),
                        "messages": [{"role": "user", "content": payload.message}],
                    },
                )
                response.raise_for_status()
                result = response.json()
    except (httpx.HTTPError, RuntimeError) as exc:
        error = type(exc).__name__
        evidence(
            "model.chat",
            "model",
            route["model_id"],
            "failure",
            {"provider_id": route["provider_id"], "error": error},
        )
        raise HTTPException(502, f"Model invocation failed: {error}")

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    evidence(
        "model.chat",
        "model",
        route["model_id"],
        "success",
        {"provider_id": route["provider_id"], "latency_ms": latency_ms},
    )
    return {
        "model_id": route["model_id"],
        "provider_id": route["provider_id"],
        "latency_ms": latency_ms,
        "result": result,
    }


@app.post("/api/agents")
def create_agent(payload: AgentCreate):
    now = utcnow()
    with store.connect() as connection:
        connection.execute(
            "INSERT INTO agents(id,name,version,status,model_id,instructions,tools,metadata,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                payload.id,
                payload.name,
                payload.version,
                "registered",
                payload.model_id,
                payload.instructions,
                json.dumps(payload.tools),
                json.dumps(payload.metadata),
                now,
                now,
            ),
        )
    evidence(
        "agent.register", "agent", payload.id, "success", {"version": payload.version}
    )
    return {"id": payload.id, "version": payload.version, "status": "registered"}


@app.get("/api/agents")
def list_agents():
    with store.connect() as connection:
        return [
            row_dict(row)
            for row in connection.execute("SELECT * FROM agents ORDER BY name")
        ]


@app.post("/api/tools")
def create_tool(payload: ToolCreate):
    now = utcnow()
    with store.connect() as connection:
        connection.execute(
            "INSERT INTO tools(id,name,kind,endpoint,status,metadata,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
            (
                payload.id,
                payload.name,
                payload.kind,
                payload.endpoint,
                "registered",
                json.dumps(payload.metadata),
                now,
                now,
            ),
        )
    evidence("tool.register", "tool", payload.id, "success", {"kind": payload.kind})
    return {"id": payload.id, "status": "registered"}


@app.get("/api/tools")
def list_tools():
    with store.connect() as connection:
        return [
            row_dict(row)
            for row in connection.execute("SELECT * FROM tools ORDER BY name")
        ]


@app.post("/api/tools/{tool_id}/approval")
def approve_tool(tool_id: str, payload: ToolApproval):
    with store.connect() as connection:
        tool = connection.execute(
            "SELECT * FROM tools WHERE id=?", (tool_id,)
        ).fetchone()
        if not tool:
            raise HTTPException(404, "Tool not found")
        metadata = json.loads(tool["metadata"] or "{}")
        metadata["approval"] = {
            "approved": payload.approved,
            "approver": payload.approver,
            "reason": payload.reason,
            "at": utcnow(),
        }
        connection.execute(
            "UPDATE tools SET metadata=?,updated_at=? WHERE id=?",
            (json.dumps(metadata), utcnow(), tool_id),
        )
    evidence(
        "tool.approval",
        "tool",
        tool_id,
        "approved" if payload.approved else "rejected",
        {"approver": payload.approver, "reason": payload.reason},
    )
    return {"id": tool_id, "approved": payload.approved}


@app.post("/api/tools/{tool_id}/execute")
async def execute_mcp_tool(tool_id: str, payload: MCPExecuteRequest):
    with store.connect() as connection:
        tool = connection.execute(
            "SELECT * FROM tools WHERE id=?", (tool_id,)
        ).fetchone()
    if not tool:
        raise HTTPException(404, "Tool not found")
    if tool["kind"] != "mcp":
        raise HTTPException(409, "Tool is not an MCP tool")

    metadata = json.loads(tool["metadata"] or "{}")
    approval = metadata.get("approval", {})
    if metadata.get("require_approval", True) and not approval.get("approved"):
        evidence("tool.execute", "tool", tool_id, "approval_required", {})
        raise HTTPException(403, "Human approval required")
    endpoint = tool["endpoint"]
    if not endpoint:
        raise HTTPException(409, "MCP endpoint is not configured")

    request_body = {
        "jsonrpc": "2.0",
        "id": str(uuid.uuid4()),
        "method": payload.method,
        "params": payload.params,
    }
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.post(
                endpoint,
                json=request_body,
                headers={"Accept": "application/json, text/event-stream"},
            )
            response.raise_for_status()
            try:
                result = response.json()
            except json.JSONDecodeError:
                result = {"body": response.text}
    except (httpx.HTTPError, OSError) as exc:
        evidence(
            "tool.execute", "tool", tool_id, "failure", {"error": type(exc).__name__}
        )
        raise HTTPException(502, f"MCP execution failed: {type(exc).__name__}") from exc

    evidence(
        "tool.execute",
        "tool",
        tool_id,
        "success",
        {"http_status": response.status_code},
    )
    return {"tool_id": tool_id, "rpc": result}


@app.post("/api/sessions")
def create_session(payload: SessionCreate):
    now = utcnow()
    with store.connect() as connection:
        connection.execute(
            "INSERT INTO sessions(id,agent_id,model_id,state,created_at,updated_at) VALUES(?,?,?,?,?,?)",
            (
                payload.id,
                payload.agent_id,
                payload.model_id,
                json.dumps(payload.state),
                now,
                now,
            ),
        )
    evidence(
        "session.create",
        "session",
        payload.id,
        "success",
        {"agent_id": payload.agent_id},
    )
    return {"id": payload.id, "state": payload.state}


@app.get("/api/sessions")
def list_sessions():
    with store.connect() as connection:
        return [
            row_dict(row)
            for row in connection.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC"
            )
        ]


@app.post("/api/tenants")
def create_tenant(payload: TenantCreate):
    now = utcnow()
    with store.connect() as connection:
        connection.execute(
            "INSERT INTO tenants(id,name,status,metadata,created_at,updated_at) VALUES(?,?,?,?,?,?)",
            (
                payload.id,
                payload.name,
                "active",
                json.dumps(payload.metadata),
                now,
                now,
            ),
        )
    evidence("tenant.register", "tenant", payload.id, "success", {})
    return {"id": payload.id, "status": "active"}


@app.get("/api/tenants")
def list_tenants():
    with store.connect() as connection:
        return [
            row_dict(row)
            for row in connection.execute("SELECT * FROM tenants ORDER BY name")
        ]


@app.post("/api/entitlements")
def create_entitlement(payload: EntitlementCreate):
    now = utcnow()
    with store.connect() as connection:
        if not connection.execute(
            "SELECT 1 FROM tenants WHERE id=?", (payload.tenant_id,)
        ).fetchone():
            raise HTTPException(404, "Tenant not found")
        connection.execute(
            "INSERT INTO entitlements(id,tenant_id,sku,status,metadata,created_at,expires_at) VALUES(?,?,?,?,?,?,?)",
            (
                payload.id,
                payload.tenant_id,
                payload.sku,
                "active",
                json.dumps(payload.metadata),
                now,
                payload.expires_at,
            ),
        )
    evidence(
        "entitlement.register",
        "entitlement",
        payload.id,
        "success",
        {"tenant_id": payload.tenant_id, "sku": payload.sku},
    )
    return {"id": payload.id, "status": "active"}


@app.get("/api/entitlements")
def list_entitlements():
    with store.connect() as connection:
        return [
            row_dict(row)
            for row in connection.execute(
                "SELECT * FROM entitlements ORDER BY created_at DESC"
            )
        ]


@app.post("/api/usage")
def record_usage(payload: UsageCreate):
    now = utcnow()
    with store.connect() as connection:
        if (
            payload.tenant_id
            and not connection.execute(
                "SELECT 1 FROM tenants WHERE id=?", (payload.tenant_id,)
            ).fetchone()
        ):
            raise HTTPException(404, "Tenant not found")
        connection.execute(
            "INSERT INTO usage_records(id,tenant_id,component_type,component_id,units,metadata,created_at) VALUES(?,?,?,?,?,?,?)",
            (
                payload.id,
                payload.tenant_id,
                payload.component_type,
                payload.component_id,
                payload.units,
                json.dumps(payload.metadata),
                now,
            ),
        )
    evidence(
        "usage.record",
        "usage",
        payload.id,
        "success",
        {
            "tenant_id": payload.tenant_id,
            "component_type": payload.component_type,
            "units": payload.units,
        },
    )
    return {"id": payload.id, "status": "recorded"}


@app.get("/api/usage")
def list_usage():
    with store.connect() as connection:
        return [
            row_dict(row)
            for row in connection.execute(
                "SELECT * FROM usage_records ORDER BY created_at DESC"
            )
        ]


@app.post("/api/knowledge/documents")
def ingest_document(payload: KnowledgeDocumentCreate):
    now = utcnow()
    with store.connect() as connection:
        connection.execute(
            "INSERT INTO knowledge_documents(id,knowledge_base_id,title,content,metadata,created_at) VALUES(?,?,?,?,?,?)",
            (
                payload.id,
                payload.knowledge_base_id,
                payload.title,
                payload.content,
                json.dumps(payload.metadata),
                now,
            ),
        )
        connection.execute(
            "INSERT INTO knowledge_fts(title,content,document_id) VALUES(?,?,?)",
            (payload.title, payload.content, payload.id),
        )
    evidence(
        "knowledge.ingest",
        "document",
        payload.id,
        "success",
        {"knowledge_base_id": payload.knowledge_base_id},
    )
    return {"id": payload.id, "status": "indexed"}


@app.get("/api/knowledge/search")
def search_knowledge(q: str, knowledge_base_id: str | None = None, limit: int = 10):
    limit = max(1, min(limit, 100))
    with store.connect() as connection:
        rows = connection.execute(
            "SELECT d.*, bm25(knowledge_fts) AS rank FROM knowledge_fts "
            "JOIN knowledge_documents d ON d.id=knowledge_fts.document_id "
            "WHERE knowledge_fts MATCH ? ORDER BY rank LIMIT ?",
            (q, limit),
        ).fetchall()
    if knowledge_base_id:
        rows = [row for row in rows if row["knowledge_base_id"] == knowledge_base_id]
    evidence(
        "knowledge.search",
        "knowledge",
        knowledge_base_id,
        "success",
        {"query_length": len(q), "hits": len(rows)},
    )
    return [
        {
            "id": row["id"],
            "title": row["title"],
            "content": row["content"],
            "metadata": row["metadata"],
            "rank": row["rank"],
        }
        for row in rows
    ]


@app.get("/api/evidence")
def list_evidence(limit: int = 100):
    limit = max(1, min(limit, 1000))
    with store.connect() as connection:
        return [
            row_dict(row)
            for row in connection.execute(
                "SELECT * FROM evidence ORDER BY created_at DESC LIMIT ?", (limit,)
            )
        ]


@app.post("/api/releases")
def create_release(component_type: str, component_id: str, version: str):
    release_id = str(uuid.uuid4())
    manifest = {
        "component_type": component_type,
        "component_id": component_id,
        "version": version,
    }
    with store.connect() as connection:
        connection.execute(
            "INSERT INTO releases(id,component_type,component_id,version,status,manifest,created_at) VALUES(?,?,?,?,?,?,?)",
            (
                release_id,
                component_type,
                component_id,
                version,
                "prepared",
                json.dumps(manifest),
                utcnow(),
            ),
        )
    evidence(
        "release.prepare",
        component_type,
        component_id,
        "success",
        {"release_id": release_id, "version": version},
    )
    return {"id": release_id, "status": "prepared", "manifest": manifest}


@app.get("/api/releases")
def list_releases():
    with store.connect() as connection:
        return [
            row_dict(row)
            for row in connection.execute(
                "SELECT * FROM releases ORDER BY created_at DESC"
            )
        ]


@app.get("/", response_class=HTMLResponse)
def operator_ui():
    return """<!doctype html><html><head><meta charset="utf-8"><title>LLM_ALPHA Operator</title>
    <style>body{font-family:system-ui;max-width:1000px;margin:2rem auto;padding:0 1rem}a{color:#2563eb}.card{border:1px solid #ddd;border-radius:8px;padding:1rem;margin:.5rem 0}</style></head>
    <body><h1>LLM_ALPHA Control Plane</h1><div class="card"><a href="/docs">API documentation</a></div>
    <div class="card"><a href="/api/providers">Providers</a> | <a href="/api/models">Models</a> | <a href="/api/agents">Agents</a></div>
    <div class="card"><a href="/api/tools">Tools</a> | <a href="/api/sessions">Sessions</a> | <a href="/api/evidence">Evidence</a></div>
    <div class="card"><a href="/health">Health</a></div></body></html>"""
