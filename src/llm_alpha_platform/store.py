import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS providers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    base_url TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'unknown',
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    provider_id TEXT NOT NULL,
    capabilities TEXT NOT NULL DEFAULT '[]',
    context_window INTEGER,
    cost_per_1k TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'registered',
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(provider_id) REFERENCES providers(id)
);
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    status TEXT NOT NULL,
    model_id TEXT,
    instructions TEXT,
    tools TEXT NOT NULL DEFAULT '[]',
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tools (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    endpoint TEXT,
    status TEXT NOT NULL DEFAULT 'registered',
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    agent_id TEXT,
    model_id TEXT,
    state TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS knowledge_documents (
    id TEXT PRIMARY KEY,
    knowledge_base_id TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evidence (
    id TEXT PRIMARY KEY,
    action TEXT NOT NULL,
    component_type TEXT,
    component_id TEXT,
    result TEXT NOT NULL,
    details TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS releases (
    id TEXT PRIMARY KEY,
    component_type TEXT NOT NULL,
    component_id TEXT NOT NULL,
    version TEXT NOT NULL,
    status TEXT NOT NULL,
    manifest TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(title, content, document_id UNINDEXED, tokenize="unicode61 remove_diacritics 2");
CREATE TABLE IF NOT EXISTS tenants (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS entitlements (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    sku TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    expires_at TEXT,
    FOREIGN KEY(tenant_id) REFERENCES tenants(id)
);
CREATE TABLE IF NOT EXISTS usage_records (
    id TEXT PRIMARY KEY,
    tenant_id TEXT,
    component_type TEXT NOT NULL,
    component_id TEXT,
    units REAL NOT NULL DEFAULT 0,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
"""

def fold_text(text: str) -> str:
    """Fold what the FTS tokenizer keeps: Vietnamese đ/Đ (not a diacritic in Unicode).

    The tokenizer (unicode61 remove_diacritics 2) strips accents such as ể or ệ;
    index and query text both pass through here so "duong" matches "đường".
    """
    return text.replace("đ", "d").replace("Đ", "D")


def _rebuild_knowledge_fts(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        DROP TABLE IF EXISTS knowledge_fts;
        CREATE VIRTUAL TABLE knowledge_fts USING fts5(
            title, content, document_id UNINDEXED,
            tokenize="unicode61 remove_diacritics 2"
        );
        """
    )
    rows = connection.execute(
        "SELECT id,title,content FROM knowledge_documents"
    ).fetchall()
    connection.executemany(
        "INSERT INTO knowledge_fts(title,content,document_id) VALUES(?,?,?)",
        [(fold_text(row[1]), fold_text(row[2]), row[0]) for row in rows],
    )


# Each entry upgrades the database by one version. Never edit a released entry;
# append a new one instead. PRAGMA user_version records the applied version.
# An entry is SQL, or a function for steps that need Python.
MIGRATIONS: list[str | Callable[[sqlite3.Connection], None]] = [
    # 1: incident tracking and evidence indexes
    """
    CREATE TABLE IF NOT EXISTS incidents (
        id TEXT PRIMARY KEY,
        component_type TEXT NOT NULL,
        component_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        severity TEXT NOT NULL DEFAULT 'error',
        status TEXT NOT NULL DEFAULT 'open',
        message TEXT,
        details TEXT NOT NULL DEFAULT '{}',
        occurrences INTEGER NOT NULL DEFAULT 1,
        first_seen TEXT NOT NULL,
        last_seen TEXT NOT NULL,
        resolved_at TEXT,
        resolution TEXT
    );
    CREATE UNIQUE INDEX IF NOT EXISTS incidents_open_unique
        ON incidents(component_type, component_id, kind) WHERE status='open';
    CREATE INDEX IF NOT EXISTS incidents_status ON incidents(status, last_seen);
    CREATE INDEX IF NOT EXISTS evidence_created_at ON evidence(created_at);
    CREATE INDEX IF NOT EXISTS knowledge_documents_kb
        ON knowledge_documents(knowledge_base_id);
    """,
    # 2: keep the seeded Foundry agent endpoint in data instead of in code
    """
    UPDATE providers
       SET metadata = json_set(metadata, '$.agent_endpoint',
           'https://alpha-llm-resource.services.ai.azure.com/api/projects/alpha-llm/agents/alpha-super-copilot-router/endpoint/protocols/invocations?api-version=v1')
     WHERE id = 'azure-foundry'
       AND json_extract(metadata, '$.agent_endpoint') IS NULL
       AND json_extract(metadata, '$.agent') = 'alpha-super-copilot-router';
    """,
    # 3: accent-insensitive (Vietnamese) knowledge search; reindex existing documents
    _rebuild_knowledge_fts,
    # 4: per-model circuit breaker, tenant API keys, rate windows, metered cost
    """
    CREATE TABLE IF NOT EXISTS model_health (
        model_id TEXT PRIMARY KEY,
        state TEXT NOT NULL DEFAULT 'closed',
        consecutive_failures INTEGER NOT NULL DEFAULT 0,
        successes INTEGER NOT NULL DEFAULT 0,
        failures INTEGER NOT NULL DEFAULT 0,
        opened_at REAL,
        probe_at REAL,
        cooldown_seconds REAL NOT NULL DEFAULT 0,
        latency_ewma_ms REAL,
        last_error TEXT,
        updated_at REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS api_keys (
        id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL,
        name TEXT NOT NULL,
        prefix TEXT NOT NULL,
        key_hash TEXT NOT NULL UNIQUE,
        status TEXT NOT NULL DEFAULT 'active',
        allowed_models TEXT NOT NULL DEFAULT '[]',
        rate_limit_rpm INTEGER,
        budget_limit REAL,
        budget_period TEXT NOT NULL DEFAULT 'monthly',
        expires_at TEXT,
        last_used_at TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY(tenant_id) REFERENCES tenants(id)
    );
    CREATE TABLE IF NOT EXISTS rate_windows (
        api_key_id TEXT NOT NULL,
        window_start INTEGER NOT NULL,
        count INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY(api_key_id, window_start)
    );
    ALTER TABLE usage_records ADD COLUMN cost REAL;
    ALTER TABLE usage_records ADD COLUMN api_key_id TEXT;
    CREATE INDEX IF NOT EXISTS usage_records_key_time
        ON usage_records(api_key_id, created_at);
    CREATE INDEX IF NOT EXISTS usage_records_tenant_time
        ON usage_records(tenant_id, created_at);
    """,
]


class Store:
    def __init__(self, db_path: str | Path):
        self.open(db_path)

    def open(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(SCHEMA)
            self._migrate(connection)

    @staticmethod
    def _migrate(connection: sqlite3.Connection) -> None:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        for index, script in enumerate(MIGRATIONS[version:], start=version + 1):
            if callable(script):
                script(connection)
            else:
                connection.executescript(script)
            connection.execute(f"PRAGMA user_version={index}")

    @property
    def schema_version(self) -> int:
        with self.connect() as connection:
            return connection.execute("PRAGMA user_version").fetchone()[0]

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=10000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def prune_evidence(self, max_rows: int) -> int:
        if max_rows <= 0:
            return 0
        with self.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM evidence WHERE id IN ("
                "SELECT id FROM evidence ORDER BY created_at DESC LIMIT -1 OFFSET ?)",
                (max_rows,),
            )
            return cursor.rowcount

    def prune_rate_windows(self, before_window: int) -> int:
        with self.connect() as connection:
            return connection.execute(
                "DELETE FROM rate_windows WHERE window_start < ?", (before_window,)
            ).rowcount
