# LLM_ALPHA Platform

Local-first unified AI control plane for providers, models, agents, tools, sessions, knowledge, releases, and evidence.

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

Set `LLM_ALPHA_OPERATOR_KEY` to protect `/api/*`. Optional role header:

- `x-llm-alpha-role: reader` for read-only use
- `x-llm-alpha-role: auditor`
- `x-llm-alpha-role: operator`

## MCP server

```bash
python -m llm_alpha_platform.mcp_server
```

The MCP server listens on `127.0.0.1:18082` by default using streamable HTTP.

Environment overrides:

- `LLM_ALPHA_MCP_HOST`
- `LLM_ALPHA_MCP_PORT`
- `LLM_ALPHA_URL`

## Docker

```bash
docker compose up --build
```

## Test

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m compileall -q src
```

`/v1/*` returns `503 gateway_not_configured` until `LLM_ALPHA_GATEWAY_KEY` is set; this is expected.
