"""LangGraph adapter emits schema-valid events."""

from __future__ import annotations

import pytest

from trajectorycal.adapters.collector import InMemoryEventCollector
from trajectorycal.adapters.langgraph import LangGraphTrajectoryAdapter
from trajectorycal.schema.validators import validate_step_indices_monotonic


def test_langgraph_adapter_emits_valid_event_sequence() -> None:
    collector = InMemoryEventCollector()
    adapter = LangGraphTrajectoryAdapter(trace_id="trace-adapter-001", collector=collector)

    adapter.emit_system("demo start")
    adapter.emit_plan_update("use math tool")
    adapter.emit_llm_call(model_id="mock", confidence=0.8, content="plan text")
    adapter.emit_tool_call("math_eval", arguments={"expr": "1+1"})
    adapter.emit_tool_result("math_eval", success=True, output="2")
    adapter.emit_llm_call(model_id="mock", confidence=0.7, content="done")

    assert len(collector.events) == 6
    assert collector.events[0].step_index == 0
    assert collector.events[-1].step_index == 5
    assert all(event.trace_id == "trace-adapter-001" for event in collector.events)
    validate_step_indices_monotonic(collector.events)

    event_types = [event.event_type for event in collector.events]
    assert event_types == [
        "system",
        "plan_update",
        "llm_call",
        "tool_call",
        "tool_result",
        "llm_call",
    ]


def test_langgraph_adapter_rejects_wrong_trace_id() -> None:
    collector = InMemoryEventCollector()
    adapter = LangGraphTrajectoryAdapter(trace_id="trace-a", collector=collector)
    adapter.emit_system("ok")
    wrong = collector.events[0].model_copy(update={"trace_id": "trace-b"})
    with pytest.raises(ValueError, match="trace_id"):
        adapter.emit(wrong)
