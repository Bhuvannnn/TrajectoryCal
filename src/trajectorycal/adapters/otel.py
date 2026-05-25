"""OpenTelemetry span attributes for trace_id alignment (optional)."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def set_trajectory_span_attributes(*, trace_id: str, run_id: str) -> None:
    """Attach trajectory identifiers to the current OTel span when tracing is active."""
    try:
        from opentelemetry import trace
    except ImportError:
        return

    span = trace.get_current_span()
    if span is None or not span.is_recording():
        return

    span.set_attribute("trajectorycal.trace_id", trace_id)
    span.set_attribute("trajectorycal.run_id", run_id)
