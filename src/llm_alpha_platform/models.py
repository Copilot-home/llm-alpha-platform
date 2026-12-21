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


def known_capabilities(value: list[str] | None) -> list[str] | None:
    if value is None:
        return None
    unknown = set(value) - MODEL_CAPABILITIES
    if unknown:
        raise ValueError(
            f"unknown capabilities {sorted(unknown)}; use {sorted(MODEL_CAPABILITIES)}"
        )
    return list(dict.fromkeys(value))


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


class ProviderUpdate(BaseModel):
    """Fields left out are unchanged. kind is fixed at registration."""

    model_config = ConfigDict(extra="forbid")
    name: Name | None = None
    base_url: str | None = None
    enabled: bool | None = None
    metadata: dict | None = None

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

    _capabilities = field_validator("capabilities")(
        classmethod(lambda cls, v: known_capabilities(v))
    )


class ModelUpdate(BaseModel):
    """Fields left out are unchanged. metadata.fallbacks lists fallback model ids;
    metadata.priority (lower first) orders the priority routing strategy."""

    model_config = ConfigDict(extra="forbid")
    name: Name | None = None
    capabilities: list[str] | None = None
    context_window: int | None = Field(default=None, gt=0)
    cost_per_1k: CostPer1k | None = None
    enabled: bool | None = None
    metadata: dict | None = None

    _capabilities = field_validator("capabilities")(
        classmethod(lambda cls, v: known_capabilities(v))
    )


class AgentCreate(BaseModel):
    id: ComponentId
    name: Name
    version: str = Field(default="1", min_length=1, max_length=64)
    model_id: str | None = None
    instructions: str | None = None
    tools: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


class AgentUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Name | None = None
    version: str | None = Field(default=None, min_length=1, max_length=64)
    status: Literal["registered", "active", "disabled"] | None = None
    model_id: str | None = None
    instructions: str | None = None
    tools: list[str] | None = None
    metadata: dict | None = None


class ToolCreate(BaseModel):
    id: ComponentId
    name: Name
    kind: Annotated[str, Field(min_length=1, max_length=64)]
    endpoint: str | None = None
    metadata: dict = Field(default_factory=dict)


class ToolUpdate(BaseModel):
    """Changing the endpoint voids the existing approval."""

    model_config = ConfigDict(extra="forbid")
    name: Name | None = None
    endpoint: str | None = None
    metadata: dict | None = None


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
    # priority: metadata.priority (lower first); cost: cheapest cost_per_1k first;
    # latency: lowest measured latency first (unmeasured models are tried first).
    strategy: Literal["priority", "cost", "latency"] = "priority"


class RouteResponse(BaseModel):
    model_id: str
    provider_id: str
    reason: str
    strategy: str
    fallbacks: list[str]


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


class GatewayChatRequest(BaseModel):
    model: str
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    stream_options: dict[str, Any] | None = None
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
    # MCP tool names this server may run with tools/call; None allows all.
    allowed_tools: list[Annotated[str, Field(min_length=1)]] | None = None


class MCPExecuteRequest(BaseModel):
    method: str = "tools/call"
    params: dict = Field(default_factory=dict)
    # When set, the agent must list this tool among its tools.
    agent_id: str | None = None


class TenantCreate(BaseModel):
    id: ComponentId
    name: Name
    metadata: dict = Field(default_factory=dict)


class TenantUpdate(BaseModel):
    """A suspended tenant's API keys are refused by the gateway."""

    model_config = ConfigDict(extra="forbid")
    name: Name | None = None
    status: Literal["active", "suspended"] | None = None
    metadata: dict | None = None


class ApiKeyCreate(BaseModel):
    name: Name
    # Model ids this key may call; empty allows every enabled model.
    allowed_models: list[ComponentId] = Field(default_factory=list)
    rate_limit_rpm: int | None = Field(default=None, gt=0)
    budget_limit: float | None = Field(default=None, ge=0)
    budget_period: Literal["monthly", "total"] = "monthly"
    expires_at: datetime | None = None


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
