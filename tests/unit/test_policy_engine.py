"""Unit tests for PolicyEngine threshold boundaries."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from trajectorycal.policy.actions import PolicyAction
from trajectorycal.policy.engine import PolicyEngine
from trajectorycal.policy.thresholds import PolicyThresholds
from trajectorycal.policy.verifiers import RuleBasedVerifier
from trajectorycal.schema.events import Trajectory, TrajectoryEvent


def _thresholds() -> PolicyThresholds:
    return PolicyThresholds(
        continue_min=0.65,
        request_data_min=0.50,
        run_verifier_min=0.35,
        escalate_human_min=0.15,
    )


@pytest.mark.parametrize(
    ("p_success", "expected"),
    [
        (0.70, PolicyAction.CONTINUE),
        (0.65, PolicyAction.CONTINUE),
        (0.64, PolicyAction.REQUEST_DATA),
        (0.50, PolicyAction.REQUEST_DATA),
        (0.49, PolicyAction.RUN_VERIFIER),
        (0.35, PolicyAction.RUN_VERIFIER),
        (0.34, PolicyAction.ESCALATE_HUMAN),
        (0.15, PolicyAction.ESCALATE_HUMAN),
        (0.14, PolicyAction.STOP),
        (0.0, PolicyAction.STOP),
    ],
)
def test_policy_engine_threshold_boundaries(p_success: float, expected: PolicyAction) -> None:
    engine = PolicyEngine(_thresholds())
    decision = engine.decide(p_success)
    assert decision.action == expected


def test_verifier_escalates_on_high_tool_error_rate() -> None:
    events = [
        TrajectoryEvent(
            trace_id="t1",
            run_id="r1",
            step_index=0,
            timestamp=datetime.now(tz=UTC),
            event_type="tool_result",
            payload={"tool_name": "search", "success": False},
        ),
        TrajectoryEvent(
            trace_id="t1",
            run_id="r1",
            step_index=1,
            timestamp=datetime.now(tz=UTC),
            event_type="tool_result",
            payload={"tool_name": "search", "success": False},
        ),
    ]
    trajectory = Trajectory(trace_id="t1", events=events)
    engine = PolicyEngine(_thresholds(), verifier=RuleBasedVerifier(tool_error_rate_threshold=0.5))
    decision = engine.decide(0.40, trajectory=trajectory)
    assert decision.action == PolicyAction.ESCALATE_HUMAN
    assert "verifier" in decision.reason.lower() or "tool_error_rate" in decision.reason.lower()
