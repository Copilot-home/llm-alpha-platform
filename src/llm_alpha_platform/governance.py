"""Tenant API keys for the inference gateway: budgets, rate limits, metering.

A key is shown once when it is issued; only its SHA-256 is stored. Each key
belongs to a tenant and may restrict models, requests per minute, and spend
per budget period. Every metered call writes a usage record with its cost, so
budgets are enforced from the same data operators read in /api/usage.
"""

import hashlib
import hmac
import json
import secrets
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .store import Store

KEY_PREFIX = "llma_"


def hash_key(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


@dataclass(frozen=True)
class KeyContext:
    id: str
    tenant_id: str
    allowed_models: tuple[str, ...]
    rate_limit_rpm: int | None
    budget_limit: float | None
    budget_period: str

    def allows(self, model_id: str) -> bool:
        return not self.allowed_models or model_id in self.allowed_models


@dataclass(frozen=True)
class Rejection:
    status: int
    code: str
    message: str
    retry_after: int | None = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def period_start(period: str, now: datetime | None = None) -> str | None:
    now = now or _utcnow()
    if period == "monthly":
        return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).isoformat()
    return None  # "total": the whole history counts


class KeyRegistry:
    def __init__(self, store: Store):
        self.store = store

    # -- lifecycle ---------------------------------------------------------

    def issue(
        self,
        tenant_id: str,
        name: str,
        *,
        allowed_models: list[str],
        rate_limit_rpm: int | None,
        budget_limit: float | None,
        budget_period: str,
        expires_at: str | None,
    ) -> dict[str, Any]:
        secret = KEY_PREFIX + secrets.token_urlsafe(32)
        key_id = "key_" + uuid.uuid4().hex[:16]
        record = {
            "id": key_id,
            "tenant_id": tenant_id,
            "name": name,
            "prefix": secret[:12],
            "status": "active",
            "allowed_models": allowed_models,
            "rate_limit_rpm": rate_limit_rpm,
            "budget_limit": budget_limit,
            "budget_period": budget_period,
            "expires_at": expires_at,
            "created_at": _utcnow().isoformat(),
        }
        with self.store.connect() as connection:
            connection.execute(
                "INSERT INTO api_keys(id,tenant_id,name,prefix,key_hash,status,"
                "allowed_models,rate_limit_rpm,budget_limit,budget_period,expires_at,"
                "created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    key_id, tenant_id, name, record["prefix"], hash_key(secret),
                    "active", json.dumps(allowed_models), rate_limit_rpm,
                    budget_limit, budget_period, expires_at, record["created_at"],
                ),
            )
        return {**record, "key": secret}

    def list(self, tenant_id: str) -> list[dict[str, Any]]:
        with self.store.connect() as connection:
            rows = connection.execute(
                "SELECT id,tenant_id,name,prefix,status,allowed_models,rate_limit_rpm,"
                "budget_limit,budget_period,expires_at,last_used_at,created_at "
                "FROM api_keys WHERE tenant_id=? ORDER BY created_at DESC",
                (tenant_id,),
            ).fetchall()
        keys = []
        for row in rows:
            key = dict(row)
            key["allowed_models"] = json.loads(key["allowed_models"] or "[]")
            key["spent"] = self.spent(key["id"], key["budget_period"])
            keys.append(key)
        return keys

    def revoke(self, key_id: str) -> bool:
        with self.store.connect() as connection:
            return (
                connection.execute(
                    "UPDATE api_keys SET status='revoked' WHERE id=? AND status='active'",
                    (key_id,),
                ).rowcount
                == 1
            )

    def any_issued(self) -> bool:
        """Whether tenant keys are in use (revoked ones too: their holders get 401)."""
        with self.store.connect() as connection:
            return bool(connection.execute("SELECT 1 FROM api_keys LIMIT 1").fetchone())

    # -- request path ------------------------------------------------------

    def authenticate(self, secret: str) -> KeyContext | Rejection | None:
        """None if the secret is not a tenant key; a Rejection if it is but may not be used."""
        if not secret.startswith(KEY_PREFIX):
            return None
        digest = hash_key(secret)
        with self.store.connect() as connection:
            row = connection.execute(
                "SELECT k.*,t.status AS tenant_status FROM api_keys k "
                "JOIN tenants t ON t.id=k.tenant_id WHERE k.key_hash=?",
                (digest,),
            ).fetchone()
        if not row or not hmac.compare_digest(row["key_hash"], digest):
            return None
        if row["status"] != "active":
            return Rejection(401, "invalid_api_key", "API key has been revoked")
        if row["tenant_status"] != "active":
            return Rejection(403, "tenant_inactive", "Tenant is not active")
        if row["expires_at"] and datetime.fromisoformat(row["expires_at"]) <= _utcnow():
            return Rejection(401, "invalid_api_key", "API key has expired")
        return KeyContext(
            id=row["id"],
            tenant_id=row["tenant_id"],
            allowed_models=tuple(json.loads(row["allowed_models"] or "[]")),
            rate_limit_rpm=row["rate_limit_rpm"],
            budget_limit=row["budget_limit"],
            budget_period=row["budget_period"],
        )

    def admit(self, key: KeyContext) -> Rejection | None:
        """Apply the per-minute rate limit and the budget; count the request."""
        if key.budget_limit is not None:
            spent = self.spent(key.id, key.budget_period)
            if spent >= key.budget_limit:
                return Rejection(
                    429,
                    "insufficient_quota",
                    f"API key budget of {key.budget_limit} is used up ({spent})",
                )
        now = time.time()
        window = int(now // 60)
        with self.store.connect() as connection:
            count = connection.execute(
                "INSERT INTO rate_windows(api_key_id,window_start,count) VALUES(?,?,1) "
                "ON CONFLICT(api_key_id,window_start) DO UPDATE SET count=count+1 "
                "RETURNING count",
                (key.id, window),
            ).fetchone()[0]
            connection.execute(
                "UPDATE api_keys SET last_used_at=? WHERE id=?",
                (_utcnow().isoformat(), key.id),
            )
        if key.rate_limit_rpm is not None and count > key.rate_limit_rpm:
            return Rejection(
                429,
                "rate_limit_exceeded",
                f"Rate limit of {key.rate_limit_rpm} requests per minute exceeded",
                retry_after=max(1, int((window + 1) * 60 - now)),
            )
        return None

    def spent(self, key_id: str, period: str) -> float:
        since = period_start(period)
        query = "SELECT COALESCE(SUM(cost),0) FROM usage_records WHERE api_key_id=?"
        params: list[Any] = [key_id]
        if since:
            query += " AND created_at >= ?"
            params.append(since)
        with self.store.connect() as connection:
            return round(float(connection.execute(query, params).fetchone()[0]), 6)
