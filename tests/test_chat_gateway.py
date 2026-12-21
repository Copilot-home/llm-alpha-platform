"""/v1/chat/completions, virtual "auto" models and CORS for browser clients."""

import importlib
import os
import tempfile
from contextlib import asynccontextmanager

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion, ChatCompletionChunk

AUTH = {"Authorization": "Bearer dev"}


@pytest.fixture
def client(monkeypatch):
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    monkeypatch.setenv("LLM_ALPHA_DB", path)
    monkeypatch.setenv("LLM_ALPHA_HEALTH_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("LLM_ALPHA_GATEWAY_KEY", "dev")
    from llm_alpha_platform.app import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def upstream(client, monkeypatch):
    """A local and a cloud provider; behaviour[provider_id] decides each call."""
    platform = importlib.import_module("llm_alpha_platform.app")
    for provider_id, base_url in [
        ("titan", "http://127.0.0.1:4000/v1"),
        ("cloud", "https://api.example.com/v1"),
    ]:
        response = client.post(
            "/api/providers",
            json={
                "id": provider_id,
                "name": provider_id,
                "kind": "openai-compatible",
                "base_url": base_url,
                "metadata": {"auth_mode": "none"},
            },
        )
        assert response.status_code == 200, response.text
    for model_id, provider_id, capabilities, cost in [
        ("gemma", "titan", ["chat", "streaming", "tool_calling"], 0.5),
        ("gpt-mini", "cloud", ["chat", "streaming", "tool_calling", "vision"], 0.1),
    ]:
        response = client.post(
            "/api/models",
            json={
                "id": model_id,
                "name": model_id,
                "provider_id": provider_id,
                "capabilities": capabilities,
                "cost_per_1k": {"input": cost, "output": cost, "currency": "USD"},
            },
        )
        assert response.status_code == 200, response.text
    behaviour = {"titan": "ok", "cloud": "ok"}
    calls = []

    def completion(model):
        return ChatCompletion.model_validate(
            {
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": f"hi from {model}"},
                    }
                ],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 1000, "total_tokens": 2000},
            }
        )

    async def chunks(model):
        for delta in ["hi ", "there"]:
            yield ChatCompletionChunk.model_validate(
                {
                    "id": "c1",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": delta}}],
                }
            )
        yield ChatCompletionChunk.model_validate(
            {
                "id": "c1",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": model,
                "choices": [],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 1000, "total_tokens": 2000},
            }
        )

    @asynccontextmanager
    async def openai_client(provider):
        class Completions:
            async def create(self, **kwargs):
                calls.append((provider["id"], kwargs))
                if behaviour[provider["id"]] == "down":
                    raise openai.APIConnectionError(
                        request=httpx.Request("POST", provider["base_url"])
                    )
                if kwargs.get("stream"):
                    return chunks(kwargs["model"])
                return completion(kwargs["model"])

        chat = type("Chat", (), {"completions": Completions()})()
        yield type("Client", (), {"chat": chat})()

    monkeypatch.setattr(platform, "gateway_openai_client", openai_client)
    return behaviour, calls


def chat(client, model, **extra):
    return client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": model, "messages": [{"role": "user", "content": "hi"}], **extra},
    )


def test_named_model_is_served(client, upstream):
    response = chat(client, "gemma")
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "hi from gemma"


def test_auto_prefers_local_and_auto_cheap_prefers_price(client, upstream):
    assert chat(client, "auto").headers["x-llm-alpha-model"] == "gemma"
    assert chat(client, "auto-cheap").headers["x-llm-alpha-model"] == "gpt-mini"
    names = [m["id"] for m in client.get("/v1/models", headers=AUTH).json()["data"]]
    assert {"auto", "auto-cheap", "auto-fast", "auto-private", "gemma"} <= set(names)


def test_auto_falls_back_to_cloud_when_local_is_down(client, upstream):
    behaviour, _ = upstream
    behaviour["titan"] = "down"
    response = chat(client, "auto")
    assert response.status_code == 200, response.text
    assert response.headers["x-llm-alpha-model"] == "gpt-mini"
    assert response.headers["x-llm-alpha-attempts"] == "2"
    # The local provider is now marked unreachable; auto-private never uses cloud.
    assert chat(client, "auto-private").status_code == 503


def test_images_need_a_vision_model(client, upstream):
    image = [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]
    response = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "auto", "messages": [{"role": "user", "content": image}]},
    )
    assert response.headers["x-llm-alpha-model"] == "gpt-mini"
    vision_only = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "auto-private", "messages": [{"role": "user", "content": image}]},
    )
    assert vision_only.status_code == 503
    assert "vision" in vision_only.json()["detail"]


def test_streaming_is_relayed_and_metered(client, upstream):
    _, calls = upstream
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
    ) as response:
        body = "".join(response.iter_text())
    assert response.status_code == 200
    assert '"content":"hi "' in body and body.rstrip().endswith("data: [DONE]")
    assert calls[-1][1]["stream_options"] == {"include_usage": True}
    usage = client.get("/api/usage").json()
    assert any(row.get("cost") == 1.0 for row in usage), usage


def test_browser_preflight_is_answered_without_a_key(client):
    response = client.options(
        "/v1/chat/completions",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] in {"*", "http://localhost:3000"}
    denied = client.get("/v1/models", headers={"Origin": "http://localhost:3000"})
    assert denied.status_code == 401
    assert "access-control-allow-origin" in denied.headers
