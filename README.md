# LLM_ALPHA Platform

Local-first unified AI control plane for providers, models, agents, tools, sessions, knowledge, releases, and evidence.

## Role

LLM_ALPHA is an internal LLM control plane for a small or medium team (about 5–30 people), especially one that uses cloud models (such as Azure AI Foundry) alongside self-hosted ones (Ollama, vLLM). It is the single place to:

- declare which providers, models, tools and agents the team uses;
- route each request to an eligible model by task and privacy, keeping private data on local models;
- record failures as incidents, skip unhealthy providers, and resolve incidents automatically when a provider recovers;
- approve which tools agents may call, and keep an evidence log for audit.

A typical setup:

1. Applications call the OpenAI-compatible `/v1` gateway instead of each vendor directly.
2. Sensitive requests use `privacy=private`, so they only reach local models.
3. Agents in an IDE read the catalogue and knowledge base through the MCP server.
4. Reviewers use the auditor role to read everything without changing anything.

### Capabilities

| Area | What it does |
|---|---|
| Catalogue | Register providers, models (capabilities, context window, cost per 1k tokens), tools, agents, tenants. Input is validated, and references between components must exist. |
| Routing | `POST /api/route` picks a model by task (`chat`, `responses`, `embeddings`, `tool_calling`, `streaming`, `vision`), privacy and minimum context window. Unhealthy providers are skipped during a cooldown, then retried. |
| Chat and gateway | `POST /api/chat` and the OpenAI-compatible `/v1` endpoints (models, chat completions, responses, embeddings, streaming). |
| Incidents | Failures are recorded by component and kind, de-duplicated by occurrence count, and auto-resolved on recovery. A background loop rechecks unhealthy providers. |
| Tools | MCP tools must be approved before `tools/list` or `tools/call` can run. |
| Knowledge | Full-text search, accent-insensitive (Vietnamese without diacritics works) and with prefix matching. |
| Tenants | Entitlements with expiry, usage records, cost estimates. |
| Releases and evidence | Release records per component; an evidence log you can filter by component, action and result. |
| Access | Operator, auditor and reader keys (see [Security](#security)). |
| MCP server | Six read-only tools over the catalogue and knowledge base. |
| CLI | `llm-alpha` health check. |

### Not designed for (yet)

- **Public multi-tenant gateway**: there is no rate limiting and no automatic per-tenant usage metering, and `/docs` is public.
- **High-throughput proxy**: it runs as a single Python process on SQLite.
- **Billing**: usage is recorded through the API, not metered by the gateway, and seeded models have no price.
- **Semantic RAG**: knowledge search is keyword-based, with no vector embeddings.
- **Agent runtime**: agents are registered and governed here, not executed.

### Known gaps

- There is no update or delete API for components yet, so test data and prices cannot be changed after registration.
- Routing can still pick a provider that has an open credential incident, because its status stays `reachable`.
- Without Azure credentials, a Foundry call takes about 25 seconds to fail, while the `DefaultAzureCredential` chain runs.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
uvicorn llm_alpha_platform.app:app --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080/` and `http://127.0.0.1:8080/docs`.

With the server running, check its health from another shell:

```bash
llm-alpha
```

`llm-alpha` calls `GET /health` on `LLM_ALPHA_URL` (default `http://127.0.0.1:8080`), so it fails if the server is not running.

To run the server and the CLI from one terminal, start the server in the background:

```bash
uvicorn llm_alpha_platform.app:app --host 127.0.0.1 --port 8080 > server.log 2>&1 &
llm-alpha
kill %1
```

## OpenAI-compatible inference gateway

The control plane exposes `GET /v1/models`, `POST /v1/responses`, and `POST /v1/embeddings` for applications such as the Azure AI Search RAG sample. This gateway routes directly to registered model deployments; it is separate from `/api/chat`, which invokes the hosted Foundry agent.

Set `LLM_ALPHA_GATEWAY_KEY` to a dedicated inference key. The gateway requires it as an `Authorization: Bearer` token and does not accept `LLM_ALPHA_OPERATOR_KEY`; keep both values in a secret store and never commit them.

Only registered models with the required capabilities are eligible:

- Responses: `responses`; add `streaming` for streamed requests and `tool_calling` for function tools.
- Embeddings: `embeddings`.

For Foundry model deployments, set `FOUNDRY_PROJECT_ENDPOINT` and grant the control-plane identity the required project role. `LLM_ALPHA_AZURE_AUTH_MODE=default` is for local development; use `managed_identity` in Azure-hosted environments. For other OpenAI-compatible providers, set `base_url` and reference any API key through provider metadata `api_key_env`; use `auth_mode: "none"` only for an intentionally unauthenticated endpoint. Provider credentials are read from environment variables, not stored in the database.

The gateway forces Responses `store=false`. Embedding requests require a separately registered embedding deployment; the seeded chat models are not eligible for embeddings.

## Security

Setting any role key protects `/api/*`; send the key as `x-llm-alpha-key`. The key decides the role:

| Key | Role | Can do |
|---|---|---|
| `LLM_ALPHA_OPERATOR_KEY` | `operator` | everything |
| `LLM_ALPHA_AUDITOR_KEY` | `auditor` | read everything, including `/api/evidence` |
| `LLM_ALPHA_READER_KEY` | `reader` | read everything except `/api/evidence` |

Read-only roles may still call `POST /api/route`, `POST /api/cost/estimate` and `POST /api/knowledge/postgres/health`. The `x-llm-alpha-role` header can only lower a key's role (for example an operator key acting as `reader`), never raise it.

MCP tools must be approved through `POST /api/tools/{id}/approval` before they can run; approval cannot be set when the tool is registered and is tied to the endpoint that was approved. Set `LLM_ALPHA_TOOL_ALLOWED_HOSTS` (comma-separated host names) to restrict which hosts tool endpoints may call.

## Incidents

When a component fails, the platform opens an incident on it automatically: providers (health checks, connectivity, credentials, configuration), models (gateway or chat failures), MCP tools, the PostgreSQL knowledge backend, observability, the database, and any endpoint that raises an unhandled error. Repeated failures of the same kind are folded into one incident with an `occurrences` count. When the component succeeds again, its incidents are resolved automatically.

- `GET /api/incidents` lists open incidents (`?status=all` for history, `?component_type=provider` to filter).
- `GET /api/incidents/summary` lists the components that need attention.
- `POST /api/incidents/{id}/resolve` with `{"resolution": "...", "resolved_by": "..."}` closes one by hand.
- Providers marked `unreachable` or `degraded` are skipped by routing for `LLM_ALPHA_PROVIDER_RETRY_SECONDS` (default `60`), then tried again; a successful request marks the provider `reachable` and closes its incidents. A background task re-checks unhealthy providers every `LLM_ALPHA_HEALTH_INTERVAL_SECONDS` (default `300`, `0` disables).
- A missing Python package on a provider path (for example `aiohttp`, which the async Azure SDK needs) opens a `critical` `dependency` incident instead of being reported as a credential problem. Azure authentication failures open a provider `credential` incident from both `/api/chat` and `/v1/*`.
- `GET /health` reports `degraded` while any `error` or `critical` incident is open, and `503 unhealthy` if the database cannot be read.

Unhandled errors return `500` with an `incident_id` and never include the exception text. Duplicate ids return `409`, references to components that do not exist return `404`, and invalid input returns `422`. Resolving an incident that is already resolved returns `409`. `GET /api/evidence` can be filtered by `component_type`, `component_id`, `action` and `result`.

## Routing

`POST /api/route` picks an enabled model whose capabilities include the `task` (`chat`, `responses`, `embeddings`, `tool_calling`, `streaming`, `vision`). `max_context_window` is the minimum context the request needs. `prefer_local` ranks providers on `localhost`/`127.0.0.1` (or with metadata `local: true`) first. `privacy: "private"` only routes to local providers or providers with metadata `private: true`.

Provider `kind` is one of `azure-foundry`, `openai`, `openai-compatible`, `ollama`, `vllm`, `custom`. Model capabilities are limited to the task list above, and `cost_per_1k` is `{"input": n, "output": n, "currency": "USD"}`.

## Knowledge search

`GET /api/knowledge/search?q=...` is accent-insensitive (`trien khai` finds `Triển khai`, `duong` finds `đường`) and matches word prefixes (`dock` finds `docker`). All words in the query must match.

## Data

The SQLite database (`LLM_ALPHA_DB`, default `data/llm_alpha.db`) runs in WAL mode with foreign keys on. Schema changes are applied at startup as numbered migrations tracked in `PRAGMA user_version`. Evidence older than the newest `LLM_ALPHA_EVIDENCE_MAX_ROWS` rows (default `100000`, `0` disables pruning) is pruned at startup and on every background health-loop tick.

## MCP server

```bash
python -m llm_alpha_platform.mcp_server
```

The MCP server listens on `127.0.0.1:18082` by default using streamable HTTP and calls the control plane at `LLM_ALPHA_URL` (default `http://127.0.0.1:8080`). It exposes read-only tools, including `llm_alpha_list_incidents`.

Environment overrides:

- `LLM_ALPHA_MCP_HOST`
- `LLM_ALPHA_MCP_PORT`
- `LLM_ALPHA_URL`

## Docker

```bash
docker compose up --build
```

The container runs as a non-root user, has a health check on `/health`, and is published on `127.0.0.1:18080` only. Set `LLM_ALPHA_OPERATOR_KEY` before publishing it more widely.

The `/api/chat` Foundry agent endpoint comes from provider `metadata.agent_endpoint` or `FOUNDRY_AGENT_ENDPOINT`.

## Test

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m compileall -q src
```

`/v1/*` returns `503 gateway_not_configured` until `LLM_ALPHA_GATEWAY_KEY` is set; this is expected.
