"""Framework adapters (LangGraph, OpenTelemetry)."""

from __future__ import annotations

from trajectorycal.adapters.base import BaseAdapter, EventCollector
from trajectorycal.adapters.collector import HttpApiEventCollector, InMemoryEventCollector
from trajectorycal.adapters.langgraph import LangGraphTrajectoryAdapter
from trajectorycal.adapters.otel import set_trajectory_span_attributes

__all__ = [
    "BaseAdapter",
    "EventCollector",
    "HttpApiEventCollector",
    "InMemoryEventCollector",
    "LangGraphTrajectoryAdapter",
    "set_trajectory_span_attributes",
]
