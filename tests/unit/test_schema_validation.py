"""Schema and validator tests."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from trajectorycal.errors import SchemaValidationError
from trajectorycal.schema.events import (
    CalibrationResult,
    Contribution,
    FeatureVector,
    Trajectory,
    TrajectoryEvent,
    trajectory_event_json_schema,
)
from trajectorycal.schema.validators import (
    validate_event_payload,
    validate_payload_keys_raw,
    validate_step_indices_monotonic,
)


def _base_event(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "trace_id": "t1",
        "run_id": "r1",
        "step_index": 0,
        "timestamp": datetime(2026, 5, 24, 12, 0, 0, tzinfo=UTC),
        "event_type": "system",
        "payload": {"message": "ok"},
    }
    data.update(overrides)
    return data


def test_trajectory_event_valid() -> None:
    event = TrajectoryEvent(**_base_event())  # type: ignore[arg-type]
    assert event.event_type == "system"


def test_rejects_missing_payload_keys() -> None:
    with pytest.raises(SchemaValidationError):
        TrajectoryEvent(**_base_event(event_type="tool_call", payload={}))  # type: ignore[arg-type]


def test_rejects_non_monotonic_trajectory() -> None:
    e0 = TrajectoryEvent(**_base_event(step_index=0))
    e1 = TrajectoryEvent(
        **_base_event(step_index=2, event_type="llm_call", payload={"model_id": "m"}),
    )
    with pytest.raises(SchemaValidationError):
        Trajectory(trace_id="t1", events=[e0, e1])


def test_rejects_trace_id_mismatch_in_trajectory() -> None:
    e0 = TrajectoryEvent(**_base_event(trace_id="t1"))
    e1 = TrajectoryEvent(**_base_event(trace_id="t2", step_index=1))
    with pytest.raises(ValidationError):
        Trajectory(trace_id="t1", events=[e0, e1])


def test_feature_vector_requires_tc_feat_prefix() -> None:
    with pytest.raises(ValidationError):
        FeatureVector(trace_id="t1", features={"bad": 1.0})


def test_calibration_result_bounds() -> None:
    result = CalibrationResult(
        trace_id="t1",
        p_success=0.5,
        top_contributions=[Contribution(feature="tc_feat_x", value=0.1)],
        policy_action="continue",
        policy_reason="above threshold",
    )
    assert result.top_contributions_tuples == [("tc_feat_x", 0.1)]


def test_json_schema_export_has_title() -> None:
    schema = trajectory_event_json_schema()
    assert schema["title"] == "TrajectoryEvent"


def test_validate_step_indices_monotonic_raises() -> None:
    e0 = TrajectoryEvent(**_base_event(step_index=0))
    e1 = TrajectoryEvent(**_base_event(step_index=2))
    with pytest.raises(SchemaValidationError):
        validate_step_indices_monotonic([e0, e1])


def test_validate_payload_keys_raw() -> None:
    with pytest.raises(SchemaValidationError):
        validate_payload_keys_raw("retrieval", {})


def test_validate_event_payload_on_built_event() -> None:
    event = TrajectoryEvent(
        **_base_event(
            event_type="tool_result",
            payload={"tool_name": "x", "success": False},
        ),
    )
    validate_event_payload(event)
