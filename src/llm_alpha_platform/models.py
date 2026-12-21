from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ProviderCreate(BaseModel):
    id: str
    name: str
    kind: str
    base_url: str | None = None
    enabled: bool = True
    metadata: dict = Field(default_factory=dict)


class ModelCreate(BaseModel):
    id: str
    name: str
    provider_id: str
    capabilities: list[str] = Field(default_factory=list)
    context_window: int | None = None
    cost_per_1k: dict | None = None
    enabled: bool = True
    metadata: dict = Field(default_factory=dict)


class AgentCreate(BaseModel):
    id: str
    name: str
    version: str = "1"
    model_id: str | None = None
    instructions: str | None = None
    tools: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


class ToolCreate(BaseModel):
    id: str
    name: str
    kind: str
    endpoint: str | None = None
    metadata: dict = Field(default_factory=dict)


class SessionCreate(BaseModel):
    id: str
    agent_id: str | None = None
    model_id: str | None = None
    state: dict = Field(default_factory=dict)


class KnowledgeDocumentCreate(BaseModel):
    id: str
    knowledge_base_id: str
    title: str
    content: str
    metadata: dict = Field(default_factory=dict)


class RouteRequest(BaseModel):
    task: str = "chat"
    provider_id: str | None = None
    model_id: str | None = None
    prefer_local: bool = False
    privacy: str = "standard"
    max_context_window: int | None = None


class RouteResponse(BaseModel):
    model_id: str
    provider_id: str
    reason: str


class ChatRequest(BaseModel):
    message: str
    model_id: str | None = None
    session_id: str = "llm-alpha-default"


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
    id: str
    name: str
    metadata: dict = Field(default_factory=dict)


class EntitlementCreate(BaseModel):
    id: str
    tenant_id: str
    sku: str
    metadata: dict = Field(default_factory=dict)
    expires_at: str | None = None


class UsageCreate(BaseModel):
    id: str
    tenant_id: str | None = None
    component_type: str
    component_id: str | None = None
    units: float = 0
    metadata: dict = Field(default_factory=dict)


class IncidentResolve(BaseModel):
    resolution: str = Field(min_length=1)
    resolved_by: str = "operator"
