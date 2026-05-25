"""LangGraph node hooks → TrajectoryEvent emissions.

Call adapter helpers from graph nodes; does not import LangGraph (demo wires nodes).
See docs/ARCHITECTURE.md §13.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from trajectorycal.adapters.base import EventCollector
from trajectorycal.adapters.otel import set_trajectory_span_attributes
from trajectorycal.schema.events import TrajectoryEvent
from trajectorycal.schema.validators import EventType


class LangGraphTrajectoryAdapter:
    """Emit trajectory events for a LangGraph demo run."""

    def __init__(
        self,
        *,
        trace_id: str | None = None,
        run_id: str | None = None,
        collector: EventCollector,
        framework: str = "langgraph",
        domain: str = "demo",
        label_success: bool | None = None,
    ) -> None:
        self._trace_id = trace_id or f"trace-{uuid4().hex[:12]}"
        self._run_id = run_id or f"run-{uuid4().hex[:8]}"
        self._collector = collector
        self._framework = framework
        self._domain = domain
        self._label_success = label_success
        self._step_index = 0

    @property
    def trace_id(self) -> str:
        return self._trace_id

    @property
    def run_id(self) -> str:
        return self._run_id

    def emit(self, event: TrajectoryEvent) -> None:
        if event.trace_id != self._trace_id:
            msg = f"event trace_id {event.trace_id!r} != adapter {self._trace_id!r}"
            raise ValueError(msg)
        set_trajectory_span_attributes(trace_id=self._trace_id, run_id=self._run_id)
        self._collector.send(event)

    def emit_system(
        self,
        message: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> TrajectoryEvent:
        return self._emit(
            "system",
            {"message": message},
            metadata=metadata,
        )

    def emit_plan_update(
        self,
        plan_text: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> TrajectoryEvent:
        return self._emit(
            "plan_update",
            {"plan_text": plan_text},
            metadata=metadata,
        )

    def emit_llm_call(
        self,
        *,
        model_id: str,
        confidence: float,
        content: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TrajectoryEvent:
        payload: dict[str, Any] = {"model_id": model_id, "confidence": confidence}
        if content is not None:
            payload["content"] = content
        return self._emit("llm_call", payload, metadata=metadata)

    def emit_tool_call(
        self,
        tool_name: str,
        *,
        arguments: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TrajectoryEvent:
        payload: dict[str, Any] = {"tool_name": tool_name}
        if arguments:
            payload["arguments"] = arguments
        return self._emit("tool_call", payload, metadata=metadata)

    def emit_tool_result(
        self,
        tool_name: str,
        *,
        success: bool,
        output: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TrajectoryEvent:
        payload: dict[str, Any] = {"tool_name": tool_name, "success": success}
        if output is not None:
            payload["output"] = output
        return self._emit("tool_result", payload, metadata=metadata)

    def _emit(
        self,
        event_type: EventType,
        payload: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> TrajectoryEvent:
        meta = dict(metadata or {})
        meta.setdefault("domain", self._domain)
        if self._label_success is not None:
            meta.setdefault("label_success", self._label_success)

        event = TrajectoryEvent(
            trace_id=self._trace_id,
            run_id=self._run_id,
            step_index=self._step_index,
            timestamp=datetime.now(tz=UTC),
            event_type=event_type,
            framework=self._framework,
            payload=payload,
            metadata=meta,
        )
        self.emit(event)
        self._step_index += 1
        return event
