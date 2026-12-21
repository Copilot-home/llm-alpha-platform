import os

import httpx
from mcp.server.fastmcp import FastMCP

CONTROL_PLANE_URL = os.environ.get("LLM_ALPHA_URL", "http://127.0.0.1:8080")
# Least privilege: the MCP server only reads, so prefer the reader key.
CONTROL_PLANE_KEY = os.environ.get("LLM_ALPHA_READER_KEY") or os.environ.get(
    "LLM_ALPHA_OPERATOR_KEY"
)


def control_headers() -> dict[str, str]:
    headers = {"x-llm-alpha-role": "reader"}
    if CONTROL_PLANE_KEY:
        headers["x-llm-alpha-key"] = CONTROL_PLANE_KEY
    return headers


mcp = FastMCP(
    "LLM_ALPHA Platform",
    instructions="Read-only control-plane tools for LLM_ALPHA providers, models, agents, sessions, evidence, and incidents.",
    host=os.environ.get("LLM_ALPHA_MCP_HOST", "127.0.0.1"),
    port=int(os.environ.get("LLM_ALPHA_MCP_PORT", "18082")),
)


@mcp.tool()
async def llm_alpha_health() -> dict:
    """Return the local LLM_ALPHA control-plane health."""
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.get(f"{CONTROL_PLANE_URL}/health")
        response.raise_for_status()
        return response.json()


@mcp.tool()
async def llm_alpha_list_models() -> list:
    """List registered LLM_ALPHA models."""
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.get(
            f"{CONTROL_PLANE_URL}/api/models",
            headers=control_headers(),
        )
        response.raise_for_status()
        return response.json()


@mcp.tool()
async def llm_alpha_list_agents() -> list:
    """List registered LLM_ALPHA agents."""
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.get(
            f"{CONTROL_PLANE_URL}/api/agents",
            headers=control_headers(),
        )
        response.raise_for_status()
        return response.json()


@mcp.tool()
async def llm_alpha_route_model(
    task: str = "chat",
    model_id: str | None = None,
    provider_id: str | None = None,
    prefer_local: bool = False,
) -> dict:
    """Select an eligible registered model using the control-plane router."""
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.post(
            f"{CONTROL_PLANE_URL}/api/route",
            headers=control_headers(),
            json={
                "task": task,
                "model_id": model_id,
                "provider_id": provider_id,
                "prefer_local": prefer_local,
            },
        )
        response.raise_for_status()
        return response.json()


@mcp.tool()
async def llm_alpha_search_knowledge(
    query: str, knowledge_base_id: str | None = None
) -> list:
    """Search indexed local knowledge documents."""
    params = {"q": query}
    if knowledge_base_id:
        params["knowledge_base_id"] = knowledge_base_id
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.get(
            f"{CONTROL_PLANE_URL}/api/knowledge/search",
            headers=control_headers(),
            params=params,
        )
        response.raise_for_status()
        return response.json()


@mcp.tool()
async def llm_alpha_list_incidents(
    status: str = "open", component_type: str | None = None
) -> dict:
    """List LLM_ALPHA incidents (components that failed and need attention)."""
    params = {"status": status}
    if component_type:
        params["component_type"] = component_type
    async with httpx.AsyncClient(timeout=10) as client:
        summary = await client.get(
            f"{CONTROL_PLANE_URL}/api/incidents/summary", headers=control_headers()
        )
        summary.raise_for_status()
        items = await client.get(
            f"{CONTROL_PLANE_URL}/api/incidents",
            headers=control_headers(),
            params=params,
        )
        items.raise_for_status()
        return {"summary": summary.json(), "incidents": items.json()}


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
