from datetime import datetime
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Ids appear in URL paths, so they may not contain "/" or whitespace.
ComponentId = Annotated[
    str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:@-]*$")
]
Name = Annotated[str, Field(min_length=1, max_length=200)]

PROVIDER_KINDS = {"azure-foundry", "openai", "openai-compatible", "ollama", "vllm", "custom"}
MODEL_CAPABILITIES = {"chat", "responses", "streaming", "tool_calling", "embeddings", "vision"}
ROUTE_TASKS = ("chat", "responses", "embeddings", "tool_calling", "streaming", "vision")


def http_url(value: str | None) -> str | None:
    if value is None:
        return None
    parsed = urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("must be an http(s) URL")
    return value


class CostPer1k(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: float = Field(default=0, ge=0)
    output: float = Field(default=0, ge=0)
    currency: str = Field(default="configured_currency", min_length=1, max_length=16)


class ProviderCreate(BaseModel):
    id: ComponentId
    name: Name
    kind: str
    base_url: str | None = None
    enabled: bool = True
    metadata: dict = Field(default_factory=dict)

    @field_validator("kind")
    @classmethod
    def known_kind(cls, value: str) -> str:
        if value not in PROVIDER_KINDS:
            raise ValueError(f"kind must be one of {sorted(PROVIDER_KINDS)}")
        return value

    _base_url = field_validator("base_url")(classmethod(lambda cls, v: http_url(v)))


class ModelCreate(BaseModel):
    id: ComponentId
    name: Name
    provider_id: ComponentId
    capabilities: list[str] = Field(default_factory=list)
    context_window: int | None = Field(default=None, gt=0)
    cost_per_1k: CostPer1k | None = None
    enabled: bool = True
    metadata: dict = Field(default_factory=dict)

    @field_validator("capabilities")
    @classmethod
    def known_capabilities(cls, value: list[str]) -> list[str]:
        unknown = set(value) - MODEL_CAPABILITIES
        if unknown:
            raise ValueError(
                f"unknown capabilities {sorted(unknown)}; use {sorted(MODEL_CAPABILITIES)}"
            )
        return list(dict.fromkeys(value))


class AgentCreate(BaseModel):
    id: ComponentId
    name: Name
    version: str = Field(default="1", min_length=1, max_length=64)
    model_id: str | None = None
    instructions: str | None = None
    tools: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


class ToolCreate(BaseModel):
    id: ComponentId
    name: Name
    kind: Annotated[str, Field(min_length=1, max_length=64)]
    endpoint: str | None = None
    metadata: dict = Field(default_factory=dict)


class SessionCreate(BaseModel):
    id: ComponentId
    agent_id: str | None = None
    model_id: str | None = None
    state: dict = Field(default_factory=dict)


class KnowledgeDocumentCreate(BaseModel):
    id: ComponentId
    knowledge_base_id: ComponentId
    title: Name
    content: str = Field(min_length=1)
    metadata: dict = Field(default_factory=dict)


class RouteRequest(BaseModel):
    task: Literal[ROUTE_TASKS] = "chat"
    provider_id: str | None = None
    model_id: str | None = None
    prefer_local: bool = False
    # "private" only routes to local providers or providers marked metadata.private.
    privacy: Literal["standard", "private"] = "standard"
    # Minimum context window the request needs (tokens).
    max_context_window: int | None = Field(default=None, gt=0)


class RouteResponse(BaseModel):
    model_id: str
    provider_id: str
    reason: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    model_id: str | None = None
    session_id: str = Field(default="llm-alpha-default", min_length=1, max_length=128)


class GatewayResponsesRequest(BaseModel):
    model: str
    input: str | list[Any]
    stream: bool = False
    store: bool = False
    max_output_tokens: int | None = None
    temperature: float | None = None
    tools: list[dict[str, Any]] | None = None
    reasoning: dict[str, Any] | None = None
    model_config = ConfigDict(extra="allow")


class GatewayEmbeddingsRequest(BaseModel):
    model: str
    input: str | list[str] | list[int] | list[list[int]]
    dimensions: int | None = None
    encoding_format: str | None = None
    user: str | None = None
    model_config = ConfigDict(extra="allow")


class ToolApproval(BaseModel):
    approved: bool
    approver: str = "operator"
    reason: str | None = None


class MCPExecuteRequest(BaseModel):
    method: str = "tools/call"
    params: dict = Field(default_factory=dict)


class TenantCreate(BaseModel):
    id: ComponentId
    name: Name
    metadata: dict = Field(default_factory=dict)


class EntitlementCreate(BaseModel):
    id: ComponentId
    tenant_id: ComponentId
    sku: Annotated[str, Field(min_length=1, max_length=64)]
    metadata: dict = Field(default_factory=dict)
    expires_at: datetime | None = None


class UsageCreate(BaseModel):
    id: ComponentId
    tenant_id: str | None = None
    component_type: Annotated[str, Field(min_length=1, max_length=64)]
    component_id: str | None = None
    units: float = Field(default=0, ge=0)
    metadata: dict = Field(default_factory=dict)


class IncidentResolve(BaseModel):
    resolution: str = Field(min_length=1)
    resolved_by: str = "operator"
