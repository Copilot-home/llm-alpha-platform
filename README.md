# LLM_ALPHA Platform

Local-first unified AI control plane for providers, models, agents, tools, sessions, knowledge, releases, and evidence.

## Run

```bash
python -m pip install -e .
llm-alpha
uvicorn llm_alpha_platform.app:app --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080/` and `http://127.0.0.1:8080/docs`.

## Docker

```bash
docker compose up --build
```

## Test

```bash
python -m pytest
python -m compileall -q src
```
