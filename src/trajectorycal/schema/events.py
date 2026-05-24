"""Trajectory domain models (Pydantic v2).

See docs/ARCHITECTURE.md §3.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from trajectorycal.schema.validators import (
    EventType,
    validate_event_payload,
    validate_step_indices_monotonic,
)


class TrajectoryEvent(BaseModel):
    """Atomic unit of observability. Immutable after append."""

    model_config = {"frozen": True}

    trace_id: str
    run_id: str
    step_index: int = Field(ge=0)
    timestamp: datetime
    event_type: EventType
    framework: str = "unknown"
    payload: dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("trace_id", "run_id")
    @classmethod
    def _non_empty_id(cls, value: str) -> str:
        if not value.strip():
            msg = "trace_id and run_id must be non-empty"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_payload(self) -> TrajectoryEvent:
        validate_event_payload(self)
        return self


class Trajectory(BaseModel):
    """Ordered events plus optional run-level label (training only)."""

    trace_id: str
    events: list[TrajectoryEvent]
    label_success: bool | None = None
    domain: str = "default"

    @model_validator(mode="after")
    def _validate_events(self) -> Trajectory:
        if not self.events:
            return self
        trace_ids = {event.trace_id for event in self.events}
        if len(trace_ids) != 1 or self.trace_id not in trace_ids:
            msg = "all events must share the trajectory trace_id"
            raise ValueError(msg)
        validate_step_indices_monotonic(self.events)
        return self


class FeatureVector(BaseModel):
    """Extracted features for one trajectory (keys: tc_feat_*)."""

    trace_id: str
    features: dict[str, float]
    version: str = "v1"

    @field_validator("features")
    @classmethod
    def _feature_keys_prefixed(cls, value: dict[str, float]) -> dict[str, float]:
        for key in value:
            if not key.startswith("tc_feat_"):
                msg = f"feature key must start with tc_feat_, got {key!r}"
                raise ValueError(msg)
        return value


class Contribution(BaseModel):
    """Single feature contribution to calibrated score."""

    feature: str
    value: float


class CalibrationResult(BaseModel):
    """Calibrated success probability and policy outcome."""

    trace_id: str
    p_success: float = Field(ge=0.0, le=1.0)
    top_contributions: list[Contribution]
    policy_action: str
    policy_reason: str

    @property
    def top_contributions_tuples(self) -> list[tuple[str, float]]:
        return [(c.feature, c.value) for c in self.top_contributions]


def trajectory_event_json_schema() -> dict[str, Any]:
    """JSON Schema for TrajectoryEvent."""
    return TrajectoryEvent.model_json_schema()


def export_trajectory_event_json_schema(path: Path | None = None) -> dict[str, Any]:
    """Return JSON Schema for TrajectoryEvent; optionally write to path."""
    schema = trajectory_event_json_schema()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    return schema
