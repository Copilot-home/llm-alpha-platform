"""Failure classification and a per-model circuit breaker.

States, per model (a model belongs to exactly one provider, so this is per
provider+model):

    closed     calls flow; consecutive failures are counted
    open       calls are refused until the cooldown has passed
    half_open  after the cooldown exactly one probe call is let through;
               success closes the breaker, failure opens it again

Auth failures open the breaker at once with a longer cooldown: retrying a
rejected credential only adds latency (an Azure credential chain can take
~25 s to fail). Client errors (400, 404, 422) never count: the caller is wrong,
not the model.

State lives in SQLite so it survives restarts and is shared by workers.
"""

import time
from dataclasses import dataclass
from typing import Any

import httpx
import openai
from azure.core.exceptions import AzureError, ClientAuthenticationError
from fastapi import HTTPException

from .settings import get_settings
from .store import Store

CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"


@dataclass(frozen=True)
class Failure:
    kind: str  # auth | rate_limit | server | timeout | connectivity | client | config | dependency
    counts: bool  # counts toward opening the breaker
    trips: bool  # opens the breaker at once
    fallback: bool  # another model may succeed where this one failed
    status_code: int | None = None


def _status_failure(status: int | None) -> Failure:
    if status in (401, 403):
        return Failure("auth", True, True, True, status)
    if status == 429:
        return Failure("rate_limit", True, False, True, status)
    if status is not None and status >= 500:
        return Failure("server", True, False, True, status)
    return Failure("client", False, False, False, status)


class CredentialUnavailable(RuntimeError):
    """The provider credential could not be obtained (not a model failure)."""


def classify(exc: BaseException) -> Failure:
    if isinstance(exc, HTTPException):
        return Failure("config", False, False, True, exc.status_code)
    if isinstance(exc, ImportError):
        return Failure("dependency", False, False, True)
    if isinstance(exc, (ClientAuthenticationError, CredentialUnavailable)):
        return Failure("auth", True, True, True)
    # openai: APITimeoutError is a subclass of APIConnectionError; check it first.
    if isinstance(exc, (openai.APITimeoutError, httpx.TimeoutException)):
        return Failure("timeout", True, False, True)
    if isinstance(exc, (openai.APIConnectionError, httpx.TransportError)):
        return Failure("connectivity", True, False, True)
    if isinstance(exc, openai.APIStatusError):
        return _status_failure(exc.status_code)
    if isinstance(exc, httpx.HTTPStatusError):
        return _status_failure(exc.response.status_code)
    if isinstance(exc, AzureError):
        return Failure("server", True, False, True)
    return Failure("client", False, False, False)


class ModelHealth:
    """Circuit breaker and latency EWMA for each model, stored in model_health."""

    def __init__(self, store: Store):
        self.store = store

    def _row(self, model_id: str) -> dict[str, Any] | None:
        with self.store.connect() as connection:
            row = connection.execute(
                "SELECT * FROM model_health WHERE model_id=?", (model_id,)
            ).fetchone()
        return dict(row) if row else None

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self.store.connect() as connection:
            return {
                row["model_id"]: dict(row)
                for row in connection.execute("SELECT * FROM model_health")
            }

    @staticmethod
    def availability(row: dict[str, Any] | None, now: float | None = None) -> str | None:
        """'available', 'probe' (half-open probe allowed) or None (refuse)."""
        if not row or row["state"] == CLOSED:
            return "available"
        now = time.time() if now is None else now
        cooled = now - (row["opened_at"] or 0) >= row["cooldown_seconds"]
        if row["state"] == OPEN:
            return "probe" if cooled else None
        # half_open: a probe is in flight; let another through only if it went stale.
        stale = now - (row["probe_at"] or 0) >= row["cooldown_seconds"]
        return "probe" if stale else None

    def acquire(self, model_id: str) -> bool:
        """Claim permission to call the model; atomic for the half-open probe."""
        row = self._row(model_id)
        verdict = self.availability(row)
        if verdict == "available":
            return True
        if verdict is None:
            return False
        now = time.time()
        with self.store.connect() as connection:
            claimed = connection.execute(
                "UPDATE model_health SET state=?,probe_at=?,updated_at=? "
                "WHERE model_id=? AND state=? AND COALESCE(probe_at,0)=COALESCE(?,0)",
                (HALF_OPEN, now, now, model_id, row["state"], row["probe_at"]),
            ).rowcount
        return claimed == 1

    def success(self, model_id: str, latency_ms: float | None) -> str | None:
        """Record a success. Returns the previous state if it was not closed."""
        alpha = get_settings().latency_ewma_alpha
        now = time.time()
        previous = self._row(model_id)
        with self.store.connect() as connection:
            connection.execute(
                "INSERT INTO model_health(model_id,state,consecutive_failures,successes,"
                "failures,latency_ewma_ms,cooldown_seconds,updated_at) "
                "VALUES(?,?,0,1,0,?,0,?) "
                "ON CONFLICT(model_id) DO UPDATE SET state=excluded.state,"
                "consecutive_failures=0,successes=successes+1,opened_at=NULL,probe_at=NULL,"
                "latency_ewma_ms=CASE WHEN ? IS NULL THEN latency_ewma_ms "
                "WHEN latency_ewma_ms IS NULL THEN ? "
                "ELSE ? * ? + (1 - ?) * latency_ewma_ms END,"
                "updated_at=excluded.updated_at",
                (
                    model_id, CLOSED, latency_ms, now,
                    latency_ms, latency_ms, alpha, latency_ms, alpha,
                ),
            )
        if previous and previous["state"] != CLOSED:
            return previous["state"]
        return None

    def failure(self, model_id: str, failure: Failure) -> str | None:
        """Record a counted failure. Returns 'open' if this call opened the breaker."""
        if not failure.counts:
            return None
        settings = get_settings()
        cooldown = (
            settings.breaker_auth_cooldown_seconds
            if failure.kind == "auth"
            else settings.breaker_cooldown_seconds
        )
        now = time.time()
        previous = self._row(model_id) or {"state": CLOSED, "consecutive_failures": 0}
        consecutive = previous["consecutive_failures"] + 1
        opens = (
            failure.trips
            or previous["state"] == HALF_OPEN
            or consecutive >= settings.breaker_failure_threshold
        )
        state = OPEN if opens else previous["state"]
        with self.store.connect() as connection:
            connection.execute(
                "INSERT INTO model_health(model_id,state,consecutive_failures,successes,"
                "failures,opened_at,cooldown_seconds,last_error,updated_at) "
                "VALUES(?,?,?,0,1,?,?,?,?) "
                "ON CONFLICT(model_id) DO UPDATE SET state=excluded.state,"
                "consecutive_failures=excluded.consecutive_failures,failures=failures+1,"
                "opened_at=CASE WHEN excluded.state='open' THEN excluded.opened_at "
                "ELSE opened_at END,"
                "probe_at=NULL,cooldown_seconds=excluded.cooldown_seconds,"
                "last_error=excluded.last_error,updated_at=excluded.updated_at",
                (
                    model_id, state, consecutive,
                    now if opens else None, cooldown, failure.kind, now,
                ),
            )
        return OPEN if opens and previous["state"] != OPEN else None

    def reset(self, model_id: str) -> None:
        with self.store.connect() as connection:
            connection.execute("DELETE FROM model_health WHERE model_id=?", (model_id,))
