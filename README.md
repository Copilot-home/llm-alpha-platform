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
| Catalogue | Register, update (`PATCH`) and delete providers, models (capabilities, context window, cost per 1k tokens), tools, agents and tenants. Input is validated; references must exist, and a component still referenced cannot be deleted. |
| Routing | `POST /api/route` picks a model by task (`chat`, `responses`, `embeddings`, `tool_calling`, `streaming`, `vision`), privacy and minimum context window, ranked by `priority`, `cost` or `latency`, and returns its fallbacks. |
| Resilience | Per-model circuit breaker (closed → open → half-open probe), automatic fallback to the next model within the same request, and SDK-level retries with timeouts. |
| Chat and gateway | `POST /api/chat` and the OpenAI-compatible `/v1` endpoints (models, responses with streaming, embeddings). |
| Tenant keys | Gateway keys per tenant, with allowed models, a requests-per-minute limit, a monthly or total budget and an expiry. Token usage and its cost are metered on every call. |
| Incidents | Failures are recorded by component and kind, de-duplicated by occurrence count, and auto-resolved on recovery. A background loop rechecks unhealthy providers. |
| Tools | MCP tools must be approved before `tools/list` or `tools/call` can run. Approval can limit which MCP tool names may be called, and a call can be checked against an agent's tool list. |
| Knowledge | Full-text search, accent-insensitive (Vietnamese without diacritics works) and with prefix matching. |
| Tenants | Entitlements with expiry, usage records, cost estimates, suspension. |
| Releases and evidence | Release records per component; an evidence log you can filter by component, action and result. |
| Telemetry | OpenTelemetry metrics (requests, latency, tokens, cost, breaker changes, fallbacks, gateway rejections, HTTP server metrics), exported to Azure Monitor when configured and readable at `/api/telemetry`. |
| Access | Operator, auditor and reader keys (see [Security](#security)). |
| MCP server | Six read-only tools over the catalogue and knowledge base. |
| CLI | `llm-alpha` health check. |

### Not designed for (yet)

- **Public internet exposure**: `/docs` is public, and rate limits apply per tenant key only (not per IP or to the operator API).
- **High-throughput proxy**: it runs as a single Python process on SQLite.
- **Invoicing**: usage and cost are metered, but there are no invoices, and the seeded models have no price until you `PATCH` one.
- **Semantic RAG**: knowledge search is keyword-based, with no vector embeddings, and there is no semantic cache.
- **Agent runtime**: agents are registered and governed here, not executed.

### Known gaps

- Without Azure credentials the first Foundry call still takes about 25 seconds to fail (the `DefaultAzureCredential` chain). The breaker then opens for `LLM_ALPHA_BREAKER_AUTH_COOLDOWN_SECONDS`, so later requests skip it or fall back at once.
- There is no prompt versioning, guardrail plugin or admin UI yet.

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

The control plane exposes `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/responses`, and `POST /v1/embeddings` for applications such as the Azure AI Search RAG sample or browser clients like ChatCLI-Studio (point their OpenAI `baseUrl` at `http://<host>:8080/v1`). This gateway routes directly to registered model deployments; it is separate from `/api/chat`, which invokes the hosted Foundry agent.

The gateway accepts an `Authorization: Bearer` token that is either the shared `LLM_ALPHA_GATEWAY_KEY` or a tenant key (below). It does not accept `LLM_ALPHA_OPERATOR_KEY`; keep every key in a secret store and never commit it. Until one of them exists, `/v1/*` returns `503 gateway_not_configured`.

### Tenant keys

```bash
curl -X POST http://127.0.0.1:8080/api/tenants/acme/keys -H 'Content-Type: application/json' \
  -d '{"name": "rag-app", "allowed_models": ["azure:gpt-5-4"], "rate_limit_rpm": 60,
       "budget_limit": 50, "budget_period": "monthly", "expires_at": "2027-12-31T00:00:00Z"}'
```

The response contains the secret (`llma_...`) once; only its SHA-256 is stored. `GET /api/tenants/{id}/keys` lists keys with what each has spent in its budget period, and `DELETE /api/keys/{key_id}` revokes one. Each call with a tenant key:

- may only use `allowed_models` (empty allows every model); `/v1/models` lists just those;
- is refused with `429 rate_limit_exceeded` and `Retry-After` above `rate_limit_rpm` requests per minute;
- is refused with `429 insufficient_quota` once the key's metered cost reaches `budget_limit` (`monthly` restarts on the 1st, UTC; `total` never does);
- is refused with `401` once the key is revoked or expired, and `403 tenant_inactive` while the tenant is suspended (`PATCH /api/tenants/{id}` with `{"status": "suspended"}`).

Every successful call that reports token usage, from `/v1/*` or `/api/chat`, writes a usage record with its tokens and cost (from the model's `cost_per_1k`), the tenant and the key. The shared gateway key is not tied to a tenant, so its usage is recorded without one.

### Virtual models

Instead of a registered model, a client may ask for a virtual model and let the gateway choose among every model with the needed capabilities:

| Model | Ranking |
|---|---|
| `auto` | `LLM_ALPHA_AUTO_STRATEGY` (default `cost`), local providers first |
| `auto-cheap` | cheapest `cost_per_1k` first (unpriced models last) |
| `auto-fast` | lowest measured latency first |
| `auto-private` | local or `metadata.private` providers only, never cloud |

Candidates that are cooling down or misconfigured are skipped; the next ones are fallbacks. Give a local model a `cost_per_1k` of `0` so cost ranking prefers it. `/v1/models` lists the virtual models first.

To serve a machine running Ollama or LM Studio behind an OpenAI-compatible bridge, register it as a provider and its models with their capabilities:

```bash
curl -X POST http://127.0.0.1:8080/api/providers -H 'Content-Type: application/json' -d \
  '{"id":"titan","name":"Titan GT77","kind":"openai-compatible","base_url":"https://<tunnel>/v1","metadata":{"auth_mode":"none","local":true}}'
curl -X POST http://127.0.0.1:8080/api/models -H 'Content-Type: application/json' -d \
  '{"id":"gemma4-agent-32k","name":"gemma4-agent-32k","provider_id":"titan","capabilities":["chat","streaming","tool_calling"],"cost_per_1k":{"input":0,"output":0,"currency":"USD"}}'
```

`metadata.local: true` marks a remote URL (a tunnel) as local hardware for `auto` and `auto-private`. When the machine is off, its breaker opens and `auto` falls back to the next model.

### Fallback and responses

A model's `metadata.fallbacks` (a list of model ids) is tried in order when the model fails with an error another model could avoid: rate limit, server error, timeout, connectivity, credential, missing configuration. Client errors (400, 404, 422) are returned at once. Fallbacks must have the same capabilities, respect `privacy`, and be allowed for the key; at most `LLM_ALPHA_FALLBACK_MAX_ATTEMPTS` models are tried. The `x-llm-alpha-model` response header names the model that answered and `x-llm-alpha-attempts` how many were tried. A stream falls back only before its first event.

Only registered models with the required capabilities are eligible:

- Chat completions: `chat`; add `streaming` for streamed requests, `tool_calling` for `tools`, and `vision` when a message has an `image_url` part. Streamed calls request a final usage chunk (`stream_options.include_usage`) so they are metered.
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

MCP tools must be approved through `POST /api/tools/{id}/approval` before they can run; approval cannot be set when the tool is registered (nor through `PATCH`) and is tied to the endpoint that was approved, so changing the endpoint requires approval again. Set `LLM_ALPHA_TOOL_ALLOWED_HOSTS` (comma-separated host names) to restrict which hosts tool endpoints may call.

An approval may carry `"allowed_tools": ["search", ...]`: `tools/call` for any other MCP tool name is refused with `403`, and `tools/list` only returns the allowed ones. `POST /api/tools/{id}/execute` with `"agent_id"` also refuses the call unless that agent lists the tool.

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

`strategy` ranks the eligible models:

| Strategy | Order |
|---|---|
| `priority` (default) | model `metadata.priority`, lower first (default `100`) |
| `cost` | `cost_per_1k` input + output, cheapest first; unpriced models last |
| `latency` | measured latency (exponential moving average), fastest first; models not yet measured go first so they get measured |

With `model_id` the order is that model, then its `metadata.fallbacks`. The response names the chosen model, the `reason`, and up to `LLM_ALPHA_FALLBACK_MAX_ATTEMPTS - 1` `fallbacks`; `/api/chat` and `/v1/*` try them in that order.

### Circuit breaker

Each model has a breaker, stored in the database so it survives restarts:

- **closed**: calls flow. `LLM_ALPHA_BREAKER_FAILURE_THRESHOLD` (default `3`) consecutive failures open it.
- **open**: routing skips the model for `LLM_ALPHA_BREAKER_COOLDOWN_SECONDS` (default `30`). A rejected credential (401/403, Azure authentication) opens it at once for `LLM_ALPHA_BREAKER_AUTH_COOLDOWN_SECONDS` (default `300`).
- **half-open**: after the cooldown exactly one probe call is let through (`reason: "half-open probe after model cooldown"`). Success closes the breaker; failure opens it again.

Rate limits, server errors, timeouts, connection failures and credential failures count. Client errors (400, 404, 422) and configuration errors do not. Before a failure reaches the breaker, the OpenAI SDK has already retried it `LLM_ALPHA_GATEWAY_MAX_RETRIES` times with backoff (connection failures only, for `/api/chat`). `GET /api/models/health` shows each model's state, failure counts, last error and latency; breaker changes are written to the evidence log as `model.breaker`.

### Catalogue changes

`PATCH /api/{providers|models|agents|tools|tenants}/{id}` changes only the fields sent. A provider's `kind` cannot change, and a new `base_url` resets its status to `unknown`. `DELETE` on the same paths returns `409` with `referenced_by` while other components use it: models of a provider, agents of a model or tool, entitlements and keys of a tenant.

Provider `kind` is one of `azure-foundry`, `openai`, `openai-compatible`, `ollama`, `vllm`, `custom`. Model capabilities are limited to the task list above, and `cost_per_1k` is `{"input": n, "output": n, "currency": "USD"}`.

## Configuration

Tunables are read from the environment on every request (pydantic-settings), so an invalid value fails loudly instead of being ignored:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_ALPHA_PROVIDER_RETRY_SECONDS` | `60` | how long an unreachable provider is skipped |
| `LLM_ALPHA_HEALTH_INTERVAL_SECONDS` | `300` | background recheck interval (`0` disables) |
| `LLM_ALPHA_EVIDENCE_MAX_ROWS` | `100000` | evidence rows kept (`0` disables pruning) |
| `LLM_ALPHA_BREAKER_FAILURE_THRESHOLD` | `3` | consecutive failures that open a breaker |
| `LLM_ALPHA_BREAKER_COOLDOWN_SECONDS` | `30` | open time before a probe |
| `LLM_ALPHA_BREAKER_AUTH_COOLDOWN_SECONDS` | `300` | open time after a credential failure |
| `LLM_ALPHA_LATENCY_EWMA_ALPHA` | `0.3` | weight of the newest latency sample |
| `LLM_ALPHA_FALLBACK_MAX_ATTEMPTS` | `3` | models tried per request |
| `LLM_ALPHA_GATEWAY_MAX_RETRIES` | `2` | SDK retries per model call |
| `LLM_ALPHA_GATEWAY_TIMEOUT_SECONDS` | `60` | timeout per model call |
| `LLM_ALPHA_AUTO_STRATEGY` | `cost` | ranking for the `auto` virtual model (`priority`, `cost`, `latency`) |
| `LLM_ALPHA_AUTO_PREFER_LOCAL` | `true` | `auto` tries local providers first |
| `LLM_ALPHA_CORS_ORIGINS` | `["*"]` | browser origins allowed to call the API (JSON list) |

## Telemetry

Metrics are recorded with the OpenTelemetry SDK: `llm_alpha.model.requests` (by model, operation, outcome), `llm_alpha.model.latency`, `llm_alpha.model.tokens` (input/output), `llm_alpha.model.cost`, `llm_alpha.breaker.transitions`, `llm_alpha.route.fallbacks`, `llm_alpha.gateway.rejections`, and FastAPI's `http.server.*` metrics. With `APPLICATIONINSIGHTS_CONNECTION_STRING` set they are exported to Azure Monitor; either way `GET /api/telemetry` returns the process's current values as OTLP JSON, and `GET /api/metrics` includes a count of breakers by state.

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

The image installs dependencies only from `requirements.lock`, with `pip --require-hashes`, so a substituted package fails the build. After changing dependencies in `pyproject.toml`, regenerate the lock and commit it:

```bash
uv pip compile pyproject.toml --generate-hashes --python-version 3.12 \
  --python-platform x86_64-manylinux_2_28 --no-header -o requirements.lock
```

The `/api/chat` Foundry agent endpoint comes from provider `metadata.agent_endpoint` or `FOUNDRY_AGENT_ENDPOINT`.

## Test

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m compileall -q src
```

`/v1/*` returns `503 gateway_not_configured` until `LLM_ALPHA_GATEWAY_KEY` is set or a tenant key is issued; this is expected.
