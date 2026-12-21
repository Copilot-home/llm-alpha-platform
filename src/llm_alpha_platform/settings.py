"""Runtime tunables, read from LLM_ALPHA_* environment variables.

Secrets (role keys, gateway key, provider API keys) are not here: they are read
where they are used so that they never end up in a settings dump.
"""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LLM_ALPHA_", extra="ignore")

    # Provider health
    provider_retry_seconds: float = Field(60, ge=0)
    health_interval_seconds: float = Field(300, ge=0)
    evidence_max_rows: int = 100_000

    # Circuit breaker, per model
    breaker_failure_threshold: int = Field(3, ge=1)
    breaker_cooldown_seconds: float = Field(30, ge=0)
    # A rejected credential will not fix itself in seconds; wait longer.
    breaker_auth_cooldown_seconds: float = Field(300, ge=0)
    latency_ewma_alpha: float = Field(0.3, gt=0, le=1)

    # Invocation
    fallback_max_attempts: int = Field(3, ge=1)
    gateway_max_retries: int = Field(2, ge=0)
    gateway_timeout_seconds: float = Field(60, gt=0)

    # Virtual models ("auto", "auto-cheap", "auto-fast", "auto-private"): the
    # gateway picks the model. "auto" ranks by this strategy, local first.
    auto_strategy: Literal["priority", "cost", "latency"] = "cost"
    auto_prefer_local: bool = True

    # Browser clients (e.g. ChatCLI-Studio) calling /v1 directly. JSON list.
    cors_origins: list[str] = ["*"]


def get_settings() -> Settings:
    """Read the environment on every call so a changed variable applies at once."""
    return Settings()
