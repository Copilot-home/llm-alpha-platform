"""OpenTelemetry metrics for model calls, breakers, fallbacks and the gateway.

Instruments are created on the global meter, so they report to whichever
MeterProvider is configured: Azure Monitor when
APPLICATIONINSIGHTS_CONNECTION_STRING is set, otherwise a local SDK provider.
Both include an in-memory reader that /api/telemetry exposes as OTLP JSON.
"""

import json
import logging
from typing import Any

from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.resources import Resource

logger = logging.getLogger("llm_alpha.telemetry")

SERVICE = Resource.create({"service.name": "llm-alpha-platform"})
reader = InMemoryMetricReader()
_exporter: str | None = None

meter = metrics.get_meter("llm_alpha_platform")
model_requests = meter.create_counter(
    "llm_alpha.model.requests", unit="{request}", description="Model invocations by outcome"
)
model_latency = meter.create_histogram(
    "llm_alpha.model.latency", unit="ms", description="Model invocation latency"
)
model_tokens = meter.create_counter(
    "llm_alpha.model.tokens", unit="{token}", description="Tokens metered by direction"
)
model_cost = meter.create_counter(
    "llm_alpha.model.cost", description="Metered cost in the model's configured currency"
)
breaker_transitions = meter.create_counter(
    "llm_alpha.breaker.transitions", description="Circuit breaker state changes"
)
fallbacks = meter.create_counter(
    "llm_alpha.route.fallbacks", description="Requests served by a fallback model"
)
gateway_rejections = meter.create_counter(
    "llm_alpha.gateway.rejections", description="Gateway requests refused before routing"
)


def configure(appinsights_connection: str | None) -> str:
    """Install the meter provider once per process; return the exporter in use."""
    global _exporter
    if _exporter:
        return _exporter
    if appinsights_connection:
        from azure.monitor.opentelemetry import configure_azure_monitor

        # Raises on a bad connection string; the caller records the incident.
        configure_azure_monitor(
            connection_string=appinsights_connection,
            metric_readers=[reader],
            resource=SERVICE,
        )
        _exporter = "azure-monitor"
    else:
        metrics.set_meter_provider(MeterProvider(metric_readers=[reader], resource=SERVICE))
        _exporter = "local"
    return _exporter


def ensure_local() -> None:
    """Fall back to the local provider if Azure Monitor could not be configured."""
    global _exporter
    if not _exporter:
        metrics.set_meter_provider(MeterProvider(metric_readers=[reader], resource=SERVICE))
        _exporter = "local"


def exporter() -> str | None:
    return _exporter


def snapshot() -> dict[str, Any]:
    data = reader.get_metrics_data()
    return json.loads(data.to_json()) if data else {"resource_metrics": []}
