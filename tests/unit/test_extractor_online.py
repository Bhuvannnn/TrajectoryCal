"""Online extraction: upto_step must not leak future events."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from trajectorycal.features.extractor import FeatureExtractor
from trajectorycal.schema.events import Trajectory, TrajectoryEvent


def _build_trajectory_with_late_failure() -> Trajectory:
    base = datetime(2026, 5, 24, 12, 0, 0, tzinfo=UTC)
    trace_id = "online-leak-test"

    def add(step: int, event_type: str, payload: dict[str, object]) -> TrajectoryEvent:
        return TrajectoryEvent(
            trace_id=trace_id,
            run_id="run-1",
            step_index=step,
            timestamp=base + timedelta(seconds=step),
            event_type=event_type,  # type: ignore[arg-type]
            framework="test",
            payload=payload,
        )

    events = [
        add(0, "system", {"message": "start"}),
        add(1, "tool_call", {"tool_name": "search"}),
        add(2, "tool_result", {"tool_name": "search", "success": True}),
        add(3, "llm_call", {"model_id": "m", "confidence": 0.9}),
        add(4, "tool_call", {"tool_name": "search"}),
        add(5, "tool_result", {"tool_name": "search", "success": True}),
        # Failure only visible from step 6 onward
        add(6, "tool_call", {"tool_name": "fail_tool"}),
        add(7, "tool_result", {"tool_name": "fail_tool", "success": False}),
        add(8, "llm_call", {"model_id": "m", "confidence": 0.2}),
        add(9, "human", {"content": "end"}),
    ]
    return Trajectory(trace_id=trace_id, events=events, label_success=False)


def test_upto_step_excludes_future_events() -> None:
    trajectory = _build_trajectory_with_late_failure()
    extractor = FeatureExtractor()
    early = extractor.extract(trajectory, upto_step=5)
    full = extractor.extract(trajectory)

    assert early.features["tc_feat_step_count"] == 6.0
    assert full.features["tc_feat_step_count"] == 10.0
    assert early.features["tc_feat_tool_error_rate"] == 0.0
    assert full.features["tc_feat_tool_error_rate"] == pytest.approx(1 / 3)


def test_upto_step_confidence_ignores_future_llm() -> None:
    trajectory = _build_trajectory_with_late_failure()
    extractor = FeatureExtractor()
    early = extractor.extract(trajectory, upto_step=5)
    full = extractor.extract(trajectory)

    assert early.features["tc_feat_conf_mean"] == pytest.approx(0.9)
    assert full.features["tc_feat_conf_mean"] == pytest.approx(0.55)


# pytest import at bottom for test_upto_step_confidence - fix by moving import top