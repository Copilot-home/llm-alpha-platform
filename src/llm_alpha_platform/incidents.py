"""Automatic incident tracking.

Any component that fails (provider, model, tool, endpoint, configuration,
knowledge backend, platform) opens an incident. Repeated failures of the same
kind on the same component are folded into one open incident and counted.
When the component later succeeds, its open incidents are resolved
automatically, so the open list is always "what still needs attention".
"""

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any

from .store import Store

logger = logging.getLogger("llm_alpha.incidents")

SEVERITIES = ("warning", "error", "critical")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class IncidentTracker:
    def __init__(self, store: Store):
        self.store = store

    def record(
        self,
        component_type: str,
        component_id: str | None,
        kind: str,
        *,
        severity: str = "error",
        message: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> str | None:
        """Open an incident or bump the matching open one. Never raises."""
        if severity not in SEVERITIES:
            severity = "error"
        component_id = component_id or "-"
        now = _utcnow()
        payload = json.dumps(details or {}, default=str)
        try:
            with self.store.connect() as connection:
                row = connection.execute(
                    "SELECT id FROM incidents WHERE status='open' AND component_type=? "
                    "AND component_id=? AND kind=?",
                    (component_type, component_id, kind),
                ).fetchone()
                if row:
                    connection.execute(
                        "UPDATE incidents SET occurrences=occurrences+1,last_seen=?,"
                        "message=COALESCE(?,message),details=?,severity=? WHERE id=?",
                        (now, message, payload, severity, row["id"]),
                    )
                    incident_id = row["id"]
                else:
                    incident_id = str(uuid.uuid4())
                    connection.execute(
                        "INSERT INTO incidents(id,component_type,component_id,kind,severity,"
                        "status,message,details,occurrences,first_seen,last_seen) "
                        "VALUES(?,?,?,?,?,'open',?,?,1,?,?)",
                        (
                            incident_id,
                            component_type,
                            component_id,
                            kind,
                            severity,
                            message,
                            payload,
                            now,
                            now,
                        ),
                    )
        except sqlite3.Error:
            logger.exception(
                "could not record incident %s/%s/%s", component_type, component_id, kind
            )
            return None
        logger.warning(
            "incident %s: %s %s %s (%s)",
            incident_id,
            component_type,
            component_id,
            kind,
            message or "",
        )
        return incident_id

    def resolve_component(
        self,
        component_type: str,
        component_id: str | None,
        *,
        kinds: tuple[str, ...] | None = None,
        resolution: str = "auto: component recovered",
    ) -> int:
        """Resolve open incidents of a component after it succeeds. Never raises."""
        component_id = component_id or "-"
        query = (
            "UPDATE incidents SET status='resolved',resolved_at=?,resolution=? "
            "WHERE status='open' AND component_type=? AND component_id=?"
        )
        params: list[Any] = [_utcnow(), resolution, component_type, component_id]
        if kinds:
            query += f" AND kind IN ({','.join('?' * len(kinds))})"
            params.extend(kinds)
        try:
            with self.store.connect() as connection:
                return connection.execute(query, params).rowcount
        except sqlite3.Error:
            logger.exception(
                "could not resolve incidents for %s/%s", component_type, component_id
            )
            return 0

    def get(self, incident_id: str) -> dict[str, Any] | None:
        with self.store.connect() as connection:
            row = connection.execute(
                "SELECT * FROM incidents WHERE id=?", (incident_id,)
            ).fetchone()
        return dict(row) if row else None

    def resolve(self, incident_id: str, resolution: str) -> dict[str, Any] | None:
        with self.store.connect() as connection:
            connection.execute(
                "UPDATE incidents SET status='resolved',resolved_at=?,resolution=? "
                "WHERE id=? AND status='open'",
                (_utcnow(), resolution, incident_id),
            )
            row = connection.execute(
                "SELECT * FROM incidents WHERE id=?", (incident_id,)
            ).fetchone()
        return dict(row) if row else None

    def list(
        self,
        status: str | None = "open",
        component_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM incidents WHERE 1=1"
        params: list[Any] = []
        if status:
            query += " AND status=?"
            params.append(status)
        if component_type:
            query += " AND component_type=?"
            params.append(component_type)
        query += " ORDER BY last_seen DESC LIMIT ?"
        params.append(max(1, min(limit, 1000)))
        with self.store.connect() as connection:
            return [dict(row) for row in connection.execute(query, params)]

    def summary(self) -> dict[str, Any]:
        with self.store.connect() as connection:
            rows = connection.execute(
                "SELECT severity,COUNT(*) AS count FROM incidents "
                "WHERE status='open' GROUP BY severity"
            ).fetchall()
            components = connection.execute(
                "SELECT component_type,component_id,COUNT(*) AS incidents,"
                "SUM(occurrences) AS occurrences,MAX(last_seen) AS last_seen "
                "FROM incidents WHERE status='open' "
                "GROUP BY component_type,component_id ORDER BY last_seen DESC"
            ).fetchall()
        by_severity = {row["severity"]: row["count"] for row in rows}
        return {
            "open": sum(by_severity.values()),
            "by_severity": by_severity,
            "components_needing_attention": [dict(row) for row in components],
        }
