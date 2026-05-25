"""OpenTelemetry OTLP export (optional, enabled via environment)."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def configure_opentelemetry() -> None:
    """Configure OTLP trace export when ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set."""
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if not endpoint:
        return

    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logger.warning("OpenTelemetry packages not available; skipping trace export")
        return

    service_name = os.environ.get("OTEL_SERVICE_NAME", "trajectorycal")
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)
    insecure = endpoint.startswith("http://")
    exporter = OTLPSpanExporter(endpoint=endpoint, insecure=insecure)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    logger.info("opentelemetry_configured", extra={"endpoint": endpoint, "service": service_name})
