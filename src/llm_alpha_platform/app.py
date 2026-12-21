import asyncio
import hmac
import json
import logging
import os
import re
import sqlite3
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from azure.core.exceptions import AzureError, ClientAuthenticationError
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from openai import APIConnectionError, APIError, AsyncOpenAI

from .incidents import IncidentTracker
from .models import (
    AgentCreate,
    ChatRequest,
    EntitlementCreate,
    GatewayEmbeddingsRequest,
    GatewayResponsesRequest,
    IncidentResolve,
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
from .store import Store, fold_text

logger = logging.getLogger("llm_alpha")

PROVIDER_ERRORS = (APIError, AzureError, httpx.HTTPError)
CONNECTIVITY_ERRORS = (APIConnectionError, httpx.TransportError)
FOUNDRY_SCOPE = "https://ai.azure.com/.default"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def row_dict(row):
    return dict(row) if row else None


def db_path_from_env() -> Path:
    return Path(os.environ.get("LLM_ALPHA_DB", "data/llm_alpha.db"))


store = Store(db_path_from_env())
incidents = IncidentTracker(store)


def evidence(
    action: str,
    component_type: str | None,
    component_id: str | None,
    result: str,
    details=None,
):
    """Append an audit record. Audit failures are logged, never raised."""
    try:
        with store.connect() as connection:
            connection.execute(
                "INSERT INTO evidence(id,action,component_type,component_id,result,details,created_at) VALUES(?,?,?,?,?,?,?)",
                (
                    str(uuid.uuid4()),
                    action,
                    component_type,
                    component_id,
                    result,
                    json.dumps(details or {}, default=str),
                    utcnow(),
                ),
            )
    except sqlite3.Error:
        logger.exception("could not record evidence for %s", action)


def configure_observability() -> None:
    appinsights_connection = os.environ.get("APPLICATIONINSIGHTS_CONNECTION_STRING")
    if not appinsights_connection:
        return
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
        incidents.record(
            "platform",
            "observability",
            "configure",
            severity="warning",
            message="Azure Monitor exporter could not be configured",
            details={"error": type(exc).__name__},
        )
    else:
        evidence(
            "observability.configure",
            "platform",
            "llm-alpha",
            "success",
            {"exporter": "azure-monitor"},
        )
        incidents.resolve_component("platform", "observability")


def seed_defaults() -> None:
    now = utcnow()
    with store.connect() as connection:
        if connection.execute("SELECT 1 FROM providers LIMIT 1").fetchone():
            return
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
                        "agent_endpoint": "https://alpha-llm-resource.services.ai.azure.com/api/projects/alpha-llm/agents/alpha-super-copilot-router/endpoint/protocols/invocations?api-version=v1",
                    }
                ),
                now,
                now,
            ),
        )
        for model_id, name, capabilities, deployment in (
            (
                "azure:gpt-5-4",
                "gpt-5.4",
                ["chat", "responses", "streaming", "tool_calling"],
                "gpt-5-4",
            ),
            ("azure:phi-4", "Phi-4", ["chat", "responses", "streaming"], "Phi-4"),
        ):
            connection.execute(
                "INSERT INTO models(id,name,provider_id,capabilities,context_window,enabled,status,metadata,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    model_id,
                    name,
                    "azure-foundry",
                    json.dumps(capabilities),
                    128000,
                    1,
                    "historically_verified",
                    json.dumps({"deployment": deployment}),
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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db_path = db_path_from_env()
    store.open(db_path)
    seed_defaults()
    configure_observability()
    pruned = store.prune_evidence(evidence_max_rows())
    if not role_keys():
        logger.warning(
            "No LLM_ALPHA_*_KEY is set: /api/* is open to anyone who can "
            "reach this port. Only bind to 127.0.0.1 in this mode."
        )
    evidence(
        "platform_startup",
        "platform",
        "llm-alpha",
        "success",
        {
            "db": str(db_path),
            "schema_version": store.schema_version,
            "evidence_pruned": pruned,
        },
    )
    interval = float(os.environ.get("LLM_ALPHA_HEALTH_INTERVAL_SECONDS", "300"))
    health_task = (
        asyncio.create_task(provider_health_loop(interval)) if interval > 0 else None
    )
    try:
        yield
    finally:
        if health_task:
            health_task.cancel()
            try:
                await health_task
            except asyncio.CancelledError:
                pass


app = FastAPI(title="LLM_ALPHA Control Plane", version="0.1.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Error handling: every failure is answered with JSON, and anything that is not
# a client mistake opens an incident on the component that failed.
# ---------------------------------------------------------------------------


def route_label(request: Request) -> str:
    route = request.scope.get("route")
    return f"{request.method} {getattr(route, 'path', request.url.path)}"


@app.exception_handler(sqlite3.IntegrityError)
async def integrity_error_handler(_request: Request, exc: sqlite3.IntegrityError):
    message = str(exc)
    if "UNIQUE" in message or "PRIMARY KEY" in message:
        detail = "A record with this id already exists"
    elif "FOREIGN KEY" in message:
        detail = "The record references a component that does not exist"
    else:
        detail = "The record violates a data constraint"
    return JSONResponse(status_code=409, content={"detail": detail})


@app.exception_handler(sqlite3.OperationalError)
async def database_error_handler(request: Request, exc: sqlite3.OperationalError):
    logger.exception("database error on %s", route_label(request))
    incident_id = incidents.record(
        "database",
        "sqlite",
        "operational_error",
        severity="critical",
        message="Database operation failed",
        details={"route": route_label(request), "error": str(exc)[:200]},
    )
    return JSONResponse(
        status_code=503,
        content={"detail": "Database unavailable", "incident_id": incident_id},
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    logger.exception("unhandled error on %s", route_label(request))
    incident_id = incidents.record(
        "endpoint",
        route_label(request),
        type(exc).__name__,
        severity="critical",
        message="Unhandled server error",
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "incident_id": incident_id},
    )


# Tables a release (or reference) may point at, keyed by component type.
COMPONENT_TABLES = {
    "provider": "providers",
    "model": "models",
    "agent": "agents",
    "tool": "tools",
    "tenant": "tenants",
}


def require_exists(
    connection: sqlite3.Connection, component_type: str, component_id: str
) -> None:
    table = COMPONENT_TABLES[component_type]
    if not connection.execute(
        f"SELECT 1 FROM {table} WHERE id=?", (component_id,)
    ).fetchone():
        raise HTTPException(404, f"{component_type.capitalize()} {component_id!r} not found")


def dependency_incident(provider_id: str, exc: ImportError) -> HTTPException:
    """A Python package the provider path needs is missing: a deployment bug."""
    incidents.record(
        "provider",
        provider_id,
        "dependency",
        severity="critical",
        message="A package required for this provider is not installed",
        details={"error": str(exc)[:200]},
    )
    return HTTPException(503, "Provider dependency missing; see incidents")


def config_incident(
    component_type: str, component_id: str, exc: HTTPException
) -> None:
    incidents.record(
        component_type,
        component_id,
        "configuration",
        message=str(exc.detail),
    )


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------


def keys_match(supplied: str | None, expected: str) -> bool:
    return supplied is not None and hmac.compare_digest(
        supplied.encode(), expected.encode()
    )


# reader < auditor < operator. Each role has its own key; a request can ask for a
# lower role with x-llm-alpha-role but never a higher one than its key grants.
ROLE_RANK = {"reader": 0, "auditor": 1, "operator": 2}
ROLE_KEY_ENV = {
    "operator": "LLM_ALPHA_OPERATOR_KEY",
    "auditor": "LLM_ALPHA_AUDITOR_KEY",
    "reader": "LLM_ALPHA_READER_KEY",
}
READ_ONLY_POST_PATHS = {
    "/api/route",
    "/api/cost/estimate",
    "/api/knowledge/postgres/health",
}


def role_keys() -> dict[str, str]:
    return {
        role: os.environ[env]
        for role, env in ROLE_KEY_ENV.items()
        if os.environ.get(env)
    }


def role_for_key(supplied: str | None) -> str | None:
    """Return the highest role whose key matches, comparing every key."""
    matched = [role for role, key in role_keys().items() if keys_match(supplied, key)]
    return max(matched, key=ROLE_RANK.__getitem__) if matched else None


@app.middleware("http")
async def operator_api_auth(request: Request, call_next):
    gateway_key = os.environ.get("LLM_ALPHA_GATEWAY_KEY")
    if request.url.path.startswith("/v1/"):
        if not gateway_key:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "message": "LLM_ALPHA inference gateway is not configured",
                        "type": "server_error",
                        "code": "gateway_not_configured",
                    }
                },
            )
        scheme, separator, supplied_key = request.headers.get(
            "authorization", ""
        ).partition(" ")
        if (
            not separator
            or scheme.lower() != "bearer"
            or not keys_match(supplied_key, gateway_key)
        ):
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
                content={
                    "error": {
                        "message": "Invalid or missing inference gateway API key",
                        "type": "authentication_error",
                        "code": "invalid_api_key",
                    }
                },
            )

    if request.url.path.startswith("/api/") and role_keys():
        key_role = role_for_key(request.headers.get("x-llm-alpha-key"))
        if key_role is None:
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
        requested = request.headers.get("x-llm-alpha-role", key_role)
        if requested not in ROLE_RANK:
            return JSONResponse(
                status_code=403,
                content={"detail": "Unknown LLM_ALPHA role"},
            )
        # The key decides the highest role; the header may only lower it.
        role = min(requested, key_role, key=ROLE_RANK.__getitem__)
        request.state.role = role
        denied = None
        if role == "reader" and request.url.path.startswith("/api/evidence"):
            denied = "Reader role cannot read the audit log"
        elif (
            role != "operator"
            and request.method not in {"GET", "HEAD"}
            and request.url.path not in READ_ONLY_POST_PATHS
        ):
            denied = f"{role.capitalize()} role is read-only"
        if denied:
            evidence(
                "auth.denied",
                "http",
                request.url.path,
                "denied",
                {"method": request.method, "role": role},
            )
            return JSONResponse(status_code=403, content={"detail": denied})
    return await call_next(request)


# ---------------------------------------------------------------------------
# Health, metrics, incidents
# ---------------------------------------------------------------------------


@app.get("/health")
def health():
    try:
        with store.connect() as connection:
            provider_count = connection.execute(
                "SELECT COUNT(*) FROM providers"
            ).fetchone()[0]
            model_count = connection.execute("SELECT COUNT(*) FROM models").fetchone()[
                0
            ]
            agent_count = connection.execute("SELECT COUNT(*) FROM agents").fetchone()[
                0
            ]
        summary = incidents.summary()
    except sqlite3.Error as exc:
        logger.exception("health check could not read the database")
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "database": "unavailable",
                "error": type(exc).__name__,
            },
        )
    by_severity = summary["by_severity"]
    degraded = by_severity.get("error", 0) or by_severity.get("critical", 0)
    return {
        "status": "degraded" if degraded else "healthy",
        "providers": provider_count,
        "models": model_count,
        "agents": agent_count,
        "open_incidents": summary["open"],
    }


@app.get("/api/incidents")
def list_incidents(
    status: Literal["open", "resolved", "all"] = "open",
    component_type: str | None = None,
    limit: int = 100,
):
    return incidents.list(
        status=None if status == "all" else status,
        component_type=component_type,
        limit=max(1, min(limit, 1000)),
    )


@app.get("/api/incidents/summary")
def incident_summary():
    return incidents.summary()


@app.post("/api/incidents/{incident_id}/resolve")
def resolve_incident(incident_id: str, payload: IncidentResolve):
    existing = incidents.get(incident_id)
    if not existing:
        raise HTTPException(404, "Incident not found")
    if existing["status"] != "open":
        raise HTTPException(409, "Incident is already resolved")
    incident = incidents.resolve(
        incident_id, f"{payload.resolved_by}: {payload.resolution}"
    )
    evidence(
        "incident.resolve",
        incident["component_type"],
        incident["component_id"],
        "resolved",
        {"incident_id": incident_id, "resolved_by": payload.resolved_by},
    )
    return incident


@app.get("/api/metrics")
def metrics():
    tables = {
        "providers": "providers",
        "models": "models",
        "agents": "agents",
        "tools": "tools",
        "sessions": "sessions",
        "documents": "knowledge_documents",
        "evidence": "evidence",
        "releases": "releases",
    }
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
            name: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for name, table in tables.items()
        }
    totals["open_incidents"] = incidents.summary()["open"]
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
    try:
        cost_per_1k = json.loads(model["cost_per_1k"] or "{}")
        input_rate = float(cost_per_1k.get("input", 0))
        output_rate = float(cost_per_1k.get("output", 0))
    except (TypeError, ValueError, AttributeError):
        incidents.record(
            "model",
            model_id,
            "invalid_cost_config",
            severity="warning",
            message="cost_per_1k is not a valid {input, output} map",
        )
        raise HTTPException(422, "Model cost configuration is invalid")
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


# ---------------------------------------------------------------------------
# Knowledge backends
# ---------------------------------------------------------------------------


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
        incidents.record(
            "knowledge_backend",
            "postgresql",
            "adapter_unavailable",
            message="LLM_ALPHA_POSTGRES_DSN is set but asyncpg is not installed",
        )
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
    except (asyncpg.PostgresError, OSError, TimeoutError) as exc:
        evidence(
            "knowledge.postgres.health",
            "knowledge_backend",
            "postgresql",
            "unreachable",
            {"error": type(exc).__name__},
        )
        incidents.record(
            "knowledge_backend",
            "postgresql",
            "unreachable",
            message="PostgreSQL knowledge backend is unreachable",
            details={"error": type(exc).__name__},
        )
        return {
            "configured": True,
            "verified": False,
            "status": "unreachable",
            "error": type(exc).__name__,
        }

    incidents.resolve_component("knowledge_backend", "postgresql")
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


# ---------------------------------------------------------------------------
# Providers and models
# ---------------------------------------------------------------------------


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


UNHEALTHY_PROVIDER_STATUSES = ("unreachable", "degraded")
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def provider_retry_seconds() -> float:
    return float(os.environ.get("LLM_ALPHA_PROVIDER_RETRY_SECONDS", "60"))


def provider_is_local(base_url: str | None, metadata: dict[str, Any]) -> bool:
    if "local" in metadata:
        return bool(metadata["local"])
    return bool(base_url) and (urlparse(base_url).hostname or "") in LOCAL_HOSTS


def provider_available(status: str | None, checked_at: str | None) -> str | None:
    """'available', 'retry' (unhealthy but past its cooldown) or None (skip).

    An unhealthy provider is skipped only for LLM_ALPHA_PROVIDER_RETRY_SECONDS
    after it was last marked, so one failure cannot remove it from routing
    forever; the next real request (or the background health check) decides.
    """
    if status not in UNHEALTHY_PROVIDER_STATUSES:
        return "available"
    try:
        marked = datetime.fromisoformat(checked_at or "")
    except ValueError:
        return "retry"
    age = (datetime.now(timezone.utc) - marked).total_seconds()
    return "retry" if age >= provider_retry_seconds() else None


def set_provider_status(provider_id: str, status: str) -> None:
    with store.connect() as connection:
        connection.execute(
            "UPDATE providers SET status=?,updated_at=? WHERE id=?",
            (status, utcnow(), provider_id),
        )


def provider_recovered(provider_id: str) -> None:
    """A real request succeeded: clear the unhealthy mark and its incidents."""
    with store.connect() as connection:
        connection.execute(
            "UPDATE providers SET status='reachable',updated_at=? "
            "WHERE id=? AND status IN ('unreachable','degraded')",
            (utcnow(), provider_id),
        )
    incidents.resolve_component(
        "provider",
        provider_id,
        kinds=("health_check", "connectivity", "configuration", "credential"),
    )


def provider_unreachable(provider_id: str) -> None:
    set_provider_status(provider_id, "unreachable")


async def check_provider(provider_id: str) -> dict[str, Any] | None:
    with store.connect() as connection:
        provider = connection.execute(
            "SELECT * FROM providers WHERE id=?", (provider_id,)
        ).fetchone()
    if not provider:
        return None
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
    set_provider_status(provider_id, status)
    if status in UNHEALTHY_PROVIDER_STATUSES:
        incidents.record(
            "provider",
            provider_id,
            "health_check",
            message=f"Provider health check: {status}",
            details={"latency_ms": latency_ms, "error": error},
        )
    elif status in ("reachable", "auth_required"):
        incidents.resolve_component(
            "provider",
            provider_id,
            kinds=("health_check", "connectivity"),
            resolution="auto: health check reachable",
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


async def recheck_unhealthy_providers() -> list[dict[str, Any]]:
    with store.connect() as connection:
        ids = [
            row["id"]
            for row in connection.execute(
                "SELECT id FROM providers WHERE enabled=1 AND status IN "
                "('unreachable','degraded')"
            )
        ]
    results = []
    for provider_id in ids:
        try:
            result = await check_provider(provider_id)
        except Exception:  # one bad provider must not stop the others
            logger.exception("background health check failed for %s", provider_id)
            continue
        if result:
            results.append(result)
    return results


async def provider_health_loop(interval: float) -> None:
    """Re-check unhealthy providers and keep the evidence table bounded."""
    while True:
        await asyncio.sleep(interval)
        try:
            await recheck_unhealthy_providers()
            store.prune_evidence(evidence_max_rows())
        except Exception:
            logger.exception("provider health loop iteration failed")


def evidence_max_rows() -> int:
    return int(os.environ.get("LLM_ALPHA_EVIDENCE_MAX_ROWS", "100000"))


@app.post("/api/providers/{provider_id}/health")
async def provider_health(provider_id: str):
    result = await check_provider(provider_id)
    if result is None:
        raise HTTPException(404, "Provider not found")
    return result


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
                json.dumps(payload.cost_per_1k.model_dump()) if payload.cost_per_1k else None,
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
            "SELECT m.*,p.kind,p.base_url,p.status AS provider_status,"
            "p.updated_at AS provider_checked_at,p.metadata AS provider_metadata "
            "FROM models m JOIN providers p ON p.id=m.provider_id "
            "WHERE m.enabled=1 AND p.enabled=1",
            (),
        ).fetchall()
    required_capability = payload.task  # every route task is also a capability
    candidates = []
    for row in rows:
        if required_capability not in json.loads(row["capabilities"] or "[]"):
            continue
        if payload.model_id and row["id"] != payload.model_id:
            continue
        if payload.provider_id and row["provider_id"] != payload.provider_id:
            continue
        if (
            payload.max_context_window
            and row["context_window"]
            and row["context_window"] < payload.max_context_window
        ):
            continue
        provider_metadata = json.loads(row["provider_metadata"] or "{}")
        local = provider_is_local(row["base_url"], provider_metadata)
        if payload.privacy == "private" and not (
            local or provider_metadata.get("private") is True
        ):
            continue
        available = provider_available(row["provider_status"], row["provider_checked_at"])
        if available is None:
            continue
        candidates.append((row, local, available))
    if not candidates:
        evidence(
            "model.route", "model", payload.model_id, "no_route", payload.model_dump()
        )
        raise HTTPException(404, "No eligible model")
    # Healthy providers first; a provider retried after its cooldown comes last.
    candidates.sort(
        key=lambda item: (
            item[2] != "available",
            payload.prefer_local and not item[1],
        )
    )
    selected, _local, availability = candidates[0]
    evidence("model.route", "model", selected["id"], "success", payload.model_dump())
    return {
        "model_id": selected["id"],
        "provider_id": selected["provider_id"],
        "reason": (
            "eligible and configured"
            if availability == "available"
            else "retrying provider after cooldown"
        ),
    }


# ---------------------------------------------------------------------------
# OpenAI-compatible inference gateway
# ---------------------------------------------------------------------------


def gateway_target(model_name: str, task: str) -> tuple[dict[str, Any], dict[str, Any]]:
    with store.connect() as connection:
        rows = connection.execute(
            "SELECT m.*,p.kind,p.base_url,p.enabled AS provider_enabled,"
            "p.status AS provider_status,p.updated_at AS provider_updated_at,"
            "p.metadata AS provider_metadata "
            "FROM models m JOIN providers p ON p.id=m.provider_id "
            "WHERE m.enabled=1 AND p.enabled=1"
        ).fetchall()

    matches = []
    for row in rows:
        metadata = json.loads(row["metadata"] or "{}")
        aliases = {
            row["id"],
            row["name"],
            metadata.get("deployment"),
            metadata.get("model"),
        }
        if model_name in aliases:
            matches.append(row)

    if not matches:
        raise HTTPException(404, "Model is not registered or enabled")
    if len(matches) > 1:
        raise HTTPException(409, "Model name is ambiguous; use its registry ID")

    row = matches[0]
    capabilities = set(json.loads(row["capabilities"] or "[]"))
    required_capability = {"responses": "responses", "embeddings": "embeddings"}[task]
    if required_capability not in capabilities:
        raise HTTPException(409, f"Registered model does not support {task}")
    if provider_available(row["provider_status"], row["provider_updated_at"]) is None:
        raise HTTPException(503, "Registered model provider is unavailable")

    route_model(RouteRequest(model_id=row["id"], task=task))
    model = dict(row)
    model["metadata"] = json.loads(model["metadata"] or "{}")
    provider = {
        "id": row["provider_id"],
        "kind": row["kind"],
        "base_url": row["base_url"],
        "metadata": json.loads(row["provider_metadata"] or "{}"),
    }
    return model, provider


def provider_api_key(provider_metadata: dict[str, Any]) -> str | None:
    """Return the provider API key, None for auth_mode='none', or raise 503."""
    api_key_env = provider_metadata.get("api_key_env")
    if api_key_env:
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise HTTPException(
                503, f"Provider API key environment variable {api_key_env} is not set"
            )
        return api_key
    if provider_metadata.get("auth_mode") == "none":
        return None
    raise HTTPException(
        503, "Configure provider metadata.api_key_env or auth_mode='none'"
    )


def azure_credential():
    from azure.identity.aio import DefaultAzureCredential, ManagedIdentityCredential

    auth_mode = os.environ.get("LLM_ALPHA_AZURE_AUTH_MODE", "default")
    if auth_mode == "managed_identity":
        client_id = os.environ.get("AZURE_CLIENT_ID")
        return (
            ManagedIdentityCredential(client_id=client_id)
            if client_id
            else ManagedIdentityCredential()
        )
    if auth_mode == "default":
        return DefaultAzureCredential()
    raise HTTPException(
        503, "LLM_ALPHA_AZURE_AUTH_MODE must be default or managed_identity"
    )


@asynccontextmanager
async def gateway_openai_client(provider: dict[str, Any]) -> AsyncIterator[AsyncOpenAI]:
    if provider["kind"] == "azure-foundry":
        from azure.ai.projects.aio import AIProjectClient

        endpoint = provider["metadata"].get("project_endpoint") or os.environ.get(
            "FOUNDRY_PROJECT_ENDPOINT"
        )
        if not endpoint:
            raise HTTPException(
                503, "FOUNDRY_PROJECT_ENDPOINT is required for Foundry model routing"
            )
        credential = azure_credential()
        project_client = AIProjectClient(endpoint=endpoint, credential=credential)
        try:
            openai_client = project_client.get_openai_client()
            try:
                yield openai_client
            finally:
                await openai_client.close()
        finally:
            await project_client.close()
            await credential.close()
        return

    if provider["kind"] not in {"openai-compatible", "openai"}:
        raise HTTPException(
            501, "Provider does not support the OpenAI inference gateway"
        )
    if not provider["base_url"]:
        raise HTTPException(503, "Provider base_url is not configured")
    api_key = provider_api_key(provider["metadata"]) or "no-key-required"
    async with AsyncOpenAI(
        base_url=provider["base_url"], api_key=api_key
    ) as openai_client:
        yield openai_client


def gateway_model_name(model: dict[str, Any]) -> str:
    metadata = model["metadata"]
    return metadata.get("deployment") or metadata.get("model") or model["name"]


def gateway_provider_error(
    action: str, model: dict[str, Any], error: Exception
) -> None:
    evidence(
        action,
        "model",
        model["id"],
        "failure",
        {"provider_id": model["provider_id"], "error": type(error).__name__},
    )
    if isinstance(error, ClientAuthenticationError):
        # Same classification as /api/chat: the provider's credential is the problem.
        incidents.record(
            "provider",
            model["provider_id"],
            "credential",
            message="Azure credential unavailable",
            details={"model_id": model["id"], "error": type(error).__name__},
        )
    elif isinstance(error, CONNECTIVITY_ERRORS):
        provider_unreachable(model["provider_id"])
        incidents.record(
            "provider",
            model["provider_id"],
            "connectivity",
            message="Model provider could not be reached",
            details={"model_id": model["id"], "error": type(error).__name__},
        )
    else:
        incidents.record(
            "model",
            model["id"],
            action,
            message="Model provider request failed",
            details={
                "provider_id": model["provider_id"],
                "error": type(error).__name__,
                "status_code": getattr(error, "status_code", None),
            },
        )


def gateway_success(action: str, model: dict[str, Any], **details: Any) -> None:
    evidence(
        action,
        "model",
        model["id"],
        "success",
        {"provider_id": model["provider_id"], **details},
    )
    incidents.resolve_component("model", model["id"], kinds=(action,))
    provider_recovered(model["provider_id"])


def validate_gateway_provider(provider: dict[str, Any]) -> None:
    try:
        if provider["kind"] == "azure-foundry":
            if not (
                provider["metadata"].get("project_endpoint")
                or os.environ.get("FOUNDRY_PROJECT_ENDPOINT")
            ):
                raise HTTPException(
                    503,
                    "FOUNDRY_PROJECT_ENDPOINT is required for Foundry model routing",
                )
            if os.environ.get("LLM_ALPHA_AZURE_AUTH_MODE", "default") not in {
                "default",
                "managed_identity",
            }:
                raise HTTPException(
                    503,
                    "LLM_ALPHA_AZURE_AUTH_MODE must be default or managed_identity",
                )
            return
        if provider["kind"] not in {"openai-compatible", "openai"}:
            raise HTTPException(
                501, "Provider does not support the OpenAI inference gateway"
            )
        if not provider["base_url"]:
            raise HTTPException(503, "Provider base_url is not configured")
        provider_api_key(provider["metadata"])
    except HTTPException as exc:
        if exc.status_code == 503:
            config_incident("provider", provider["id"], exc)
        raise


@app.get("/v1/models")
def gateway_models():
    with store.connect() as connection:
        rows = connection.execute(
            "SELECT m.id FROM models m JOIN providers p ON p.id=m.provider_id "
            "WHERE m.enabled=1 AND p.enabled=1 ORDER BY m.id"
        ).fetchall()
    return {
        "object": "list",
        "data": [
            {"id": row["id"], "object": "model", "created": 0, "owned_by": "llm-alpha"}
            for row in rows
        ],
    }


@app.post("/v1/responses")
async def gateway_responses(payload: GatewayResponsesRequest):
    if payload.store:
        raise HTTPException(400, "The LLM_ALPHA gateway requires store=false")
    model, provider = gateway_target(payload.model, "responses")
    validate_gateway_provider(provider)
    capabilities = set(json.loads(model["capabilities"] or "[]"))
    if payload.stream and "streaming" not in capabilities:
        raise HTTPException(409, "Registered model does not support streaming")
    if payload.tools and "tool_calling" not in capabilities:
        raise HTTPException(409, "Registered model does not support tool calling")

    request_body = payload.model_dump(mode="json", exclude_none=True)
    request_body["model"] = gateway_model_name(model)

    if payload.stream:

        async def event_stream():
            def error_event(exc: Exception) -> str:
                error = json.dumps(
                    {
                        "type": "error",
                        "error": {
                            "message": "Model provider request failed",
                            "type": type(exc).__name__,
                        },
                    }
                )
                return f"event: error\ndata: {error}\n\n"

            try:
                async with gateway_openai_client(provider) as openai_client:
                    stream = await openai_client.responses.create(**request_body)
                    async for event in stream:
                        yield f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"
                yield "data: [DONE]\n\n"
                gateway_success("gateway.responses", model, stream=True)
            except PROVIDER_ERRORS as exc:
                gateway_provider_error("gateway.responses", model, exc)
                yield error_event(exc)
                yield "data: [DONE]\n\n"
            except ImportError as exc:
                dependency_incident(model["provider_id"], exc)
                yield error_event(exc)
                yield "data: [DONE]\n\n"
            except Exception as exc:  # the response has started; report in-band
                logger.exception("streaming gateway response failed")
                incidents.record(
                    "endpoint",
                    "POST /v1/responses",
                    type(exc).__name__,
                    severity="critical",
                    message="Unhandled error while streaming",
                    details={"model_id": model["id"]},
                )
                yield error_event(exc)
                yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    try:
        async with gateway_openai_client(provider) as openai_client:
            response = await openai_client.responses.create(**request_body)
    except ImportError as exc:
        raise dependency_incident(model["provider_id"], exc) from exc
    except PROVIDER_ERRORS as exc:
        gateway_provider_error("gateway.responses", model, exc)
        raise HTTPException(
            502, f"Model provider request failed: {type(exc).__name__}"
        ) from exc

    gateway_success("gateway.responses", model, stream=False)
    return response.model_dump(mode="json")


@app.post("/v1/embeddings")
async def gateway_embeddings(payload: GatewayEmbeddingsRequest):
    model, provider = gateway_target(payload.model, "embeddings")
    validate_gateway_provider(provider)
    request_body = payload.model_dump(mode="json", exclude_none=True)
    request_body["model"] = gateway_model_name(model)

    try:
        async with gateway_openai_client(provider) as openai_client:
            response = await openai_client.embeddings.create(**request_body)
    except ImportError as exc:
        raise dependency_incident(model["provider_id"], exc) from exc
    except PROVIDER_ERRORS as exc:
        gateway_provider_error("gateway.embeddings", model, exc)
        raise HTTPException(
            502, f"Model provider request failed: {type(exc).__name__}"
        ) from exc

    gateway_success("gateway.embeddings", model)
    return response.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Hosted agent chat
# ---------------------------------------------------------------------------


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

    provider_id = route["provider_id"]
    model_id = route["model_id"]
    provider_metadata = json.loads(provider["metadata"] or "{}")
    model_metadata = json.loads(model["metadata"] or "{}")
    started = time.perf_counter()

    try:
        if provider["kind"] == "azure-foundry":
            endpoint = provider_metadata.get("agent_endpoint") or os.environ.get(
                "FOUNDRY_AGENT_ENDPOINT"
            )
            if not endpoint:
                raise HTTPException(
                    503,
                    "Set provider metadata.agent_endpoint or FOUNDRY_AGENT_ENDPOINT",
                )
            try:
                credential = azure_credential()
                async with credential:
                    token = (await credential.get_token(FOUNDRY_SCOPE)).token
            except ImportError as exc:
                raise dependency_incident(provider_id, exc) from exc
            except (AzureError, ValueError) as exc:
                incidents.record(
                    "provider",
                    provider_id,
                    "credential",
                    message="Azure credential unavailable",
                    details={"error": type(exc).__name__},
                )
                raise RuntimeError(
                    f"Azure credential unavailable: {type(exc).__name__}"
                ) from exc
            params = (
                {}
                if "agent_session_id" in endpoint
                else {"agent_session_id": payload.session_id}
            )
            async with httpx.AsyncClient(timeout=60) as client:
                response = await client.post(
                    endpoint,
                    params=params,
                    headers={"Authorization": f"Bearer {token}"},
                    json={"message": payload.message, "model": model_id},
                )
                response.raise_for_status()
                result = {"protocol": "invocations", "body": response.text}
        else:
            base_url = provider["base_url"]
            if not base_url:
                raise HTTPException(503, "Provider base_url is not configured")
            if "api_key_env" not in provider_metadata and (
                provider_metadata.get("auth_mode") != "none"
            ):
                provider_metadata["api_key_env"] = "OPENAI_API_KEY"
            api_key = provider_api_key(provider_metadata)
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            async with httpx.AsyncClient(timeout=60) as client:
                response = await client.post(
                    f"{base_url.rstrip('/')}/chat/completions",
                    headers=headers,
                    json={
                        "model": model_metadata.get("model", model["name"]),
                        "messages": [{"role": "user", "content": payload.message}],
                    },
                )
                response.raise_for_status()
                result = response.json()
    except HTTPException as exc:
        # dependency_incident() already recorded its own, more specific incident.
        if exc.status_code == 503 and exc.__cause__ is None:
            config_incident("provider", provider_id, exc)
        raise
    except (httpx.HTTPError, RuntimeError, ValueError) as exc:
        error = type(exc).__name__
        evidence(
            "model.chat",
            "model",
            model_id,
            "failure",
            {"provider_id": provider_id, "error": error},
        )
        if isinstance(exc, httpx.TransportError):
            provider_unreachable(provider_id)
            incidents.record(
                "provider",
                provider_id,
                "connectivity",
                message="Model provider could not be reached",
                details={"model_id": model_id, "error": error},
            )
        elif not isinstance(exc, RuntimeError):  # credential incidents are recorded above
            incidents.record(
                "model",
                model_id,
                "chat",
                message="Model invocation failed",
                details={
                    "provider_id": provider_id,
                    "error": error,
                    "status_code": getattr(
                        getattr(exc, "response", None), "status_code", None
                    ),
                },
            )
        raise HTTPException(502, f"Model invocation failed: {error}") from exc

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    incidents.resolve_component("model", model_id, kinds=("chat",))
    provider_recovered(provider_id)
    evidence(
        "model.chat",
        "model",
        model_id,
        "success",
        {"provider_id": provider_id, "latency_ms": latency_ms},
    )
    return {
        "model_id": model_id,
        "provider_id": provider_id,
        "latency_ms": latency_ms,
        "result": result,
    }


# ---------------------------------------------------------------------------
# Agents and tools
# ---------------------------------------------------------------------------


@app.post("/api/agents")
def create_agent(payload: AgentCreate):
    now = utcnow()
    with store.connect() as connection:
        if payload.model_id:
            require_exists(connection, "model", payload.model_id)
        for tool_id in payload.tools:
            require_exists(connection, "tool", tool_id)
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


def tool_allowed_hosts() -> set[str]:
    raw = os.environ.get("LLM_ALPHA_TOOL_ALLOWED_HOSTS", "")
    return {host.strip().lower() for host in raw.split(",") if host.strip()}


def validate_tool_endpoint(endpoint: str | None) -> None:
    if not endpoint:
        return
    parsed = urlparse(endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(422, "Tool endpoint must be an http(s) URL")
    allowed = tool_allowed_hosts()
    if allowed and parsed.hostname.lower() not in allowed:
        raise HTTPException(
            403, "Tool endpoint host is not in LLM_ALPHA_TOOL_ALLOWED_HOSTS"
        )


@app.post("/api/tools")
def create_tool(payload: ToolCreate):
    validate_tool_endpoint(payload.endpoint)
    # Approval can only be granted through /approval. A client must not be able
    # to register a tool that is pre-approved or exempt from approval.
    metadata = {
        key: value
        for key, value in payload.metadata.items()
        if key not in {"approval", "require_approval"}
    }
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
                json.dumps(metadata),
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
            "endpoint": tool["endpoint"],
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


def parse_mcp_response(response: httpx.Response) -> Any:
    """Decode a JSON-RPC reply sent as JSON or as an SSE stream (streamable HTTP)."""
    if "text/event-stream" in response.headers.get("content-type", ""):
        messages = []
        for line in response.text.splitlines():
            if line.startswith("data:"):
                try:
                    messages.append(json.loads(line[5:].strip()))
                except json.JSONDecodeError:
                    continue
        # The reply to our request is the last JSON-RPC message carrying a result/error.
        for message in reversed(messages):
            if isinstance(message, dict) and ("result" in message or "error" in message):
                return message
        return {"body": response.text}
    try:
        return response.json()
    except json.JSONDecodeError:
        return {"body": response.text}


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
    endpoint = tool["endpoint"]
    if not approval.get("approved") or approval.get("endpoint") != endpoint:
        evidence("tool.execute", "tool", tool_id, "approval_required", {})
        raise HTTPException(403, "Human approval required")
    if not endpoint:
        raise HTTPException(409, "MCP endpoint is not configured")
    validate_tool_endpoint(endpoint)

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
            result = parse_mcp_response(response)
    except (httpx.HTTPError, OSError) as exc:
        evidence(
            "tool.execute", "tool", tool_id, "failure", {"error": type(exc).__name__}
        )
        incidents.record(
            "tool",
            tool_id,
            "execute",
            message="MCP tool execution failed",
            details={"error": type(exc).__name__},
        )
        raise HTTPException(502, f"MCP execution failed: {type(exc).__name__}") from exc

    if isinstance(result, dict) and result.get("error"):
        incidents.record(
            "tool",
            tool_id,
            "rpc_error",
            severity="warning",
            message="MCP tool returned a JSON-RPC error",
            details={"method": payload.method},
        )
    else:
        incidents.resolve_component("tool", tool_id)
    evidence(
        "tool.execute",
        "tool",
        tool_id,
        "success",
        {"http_status": response.status_code},
    )
    return {"tool_id": tool_id, "rpc": result}


# ---------------------------------------------------------------------------
# Sessions, tenants, entitlements, usage
# ---------------------------------------------------------------------------


@app.post("/api/sessions")
def create_session(payload: SessionCreate):
    now = utcnow()
    with store.connect() as connection:
        if payload.agent_id:
            require_exists(connection, "agent", payload.agent_id)
        if payload.model_id:
            require_exists(connection, "model", payload.model_id)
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
                payload.expires_at.isoformat() if payload.expires_at else None,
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


# ---------------------------------------------------------------------------
# Knowledge documents (SQLite FTS5)
# ---------------------------------------------------------------------------


def fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 query.

    Every word is quoted (so FTS operators in user input are plain text), all
    words are required, and each matches as a prefix ("dock" finds "docker").
    """
    return " ".join(f'"{token}"*' for token in re.findall(r"\w+", fold_text(text)))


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
            (fold_text(payload.title), fold_text(payload.content), payload.id),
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
    match = fts_query(q)
    rows = []
    if match:
        query = (
            "SELECT d.*, bm25(knowledge_fts) AS rank FROM knowledge_fts "
            "JOIN knowledge_documents d ON d.id=knowledge_fts.document_id "
            "WHERE knowledge_fts MATCH ?"
        )
        params: list[Any] = [match]
        if knowledge_base_id:
            query += " AND d.knowledge_base_id=?"
            params.append(knowledge_base_id)
        query += " ORDER BY rank LIMIT ?"
        params.append(limit)
        with store.connect() as connection:
            rows = connection.execute(query, params).fetchall()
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


# ---------------------------------------------------------------------------
# Evidence and releases
# ---------------------------------------------------------------------------


@app.get("/api/evidence")
def list_evidence(
    limit: int = 100,
    component_type: str | None = None,
    component_id: str | None = None,
    action: str | None = None,
    result: str | None = None,
):
    limit = max(1, min(limit, 1000))
    query = "SELECT * FROM evidence WHERE 1=1"
    params: list[Any] = []
    for column, value in (
        ("component_type", component_type),
        ("component_id", component_id),
        ("action", action),
        ("result", result),
    ):
        if value is not None:
            query += f" AND {column}=?"
            params.append(value)
    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    with store.connect() as connection:
        return [row_dict(row) for row in connection.execute(query, params)]


@app.post("/api/releases")
def create_release(component_type: str, component_id: str, version: str):
    if component_type not in COMPONENT_TABLES:
        raise HTTPException(
            422, f"component_type must be one of {sorted(COMPONENT_TABLES)}"
        )
    if not version.strip():
        raise HTTPException(422, "version must not be empty")
    with store.connect() as connection:
        require_exists(connection, component_type, component_id)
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
    <div class="card"><a href="/api/incidents">Open incidents</a> | <a href="/api/incidents/summary">Components needing attention</a></div>
    <div class="card"><a href="/health">Health</a></div></body></html>"""
