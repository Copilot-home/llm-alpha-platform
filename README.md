# LLM_ALPHA Platform

Local-first unified AI control plane for providers, models, agents, tools, sessions, knowledge, releases, and evidence.

## Run

```bash
python -m pip install -e .
llm-alpha
uvicorn llm_alpha_platform.app:app --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080/` and `http://127.0.0.1:8080/docs`.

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
python -m pytest
python -m compileall -q src
```
