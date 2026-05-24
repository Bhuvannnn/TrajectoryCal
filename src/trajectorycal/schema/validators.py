"""Trajectory event and trajectory aggregate validators.

See docs/ARCHITECTURE.md §3 and docs/PRD.md §4.1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from trajectorycal.errors import SchemaValidationError

if TYPE_CHECKING:
    from trajectorycal.schema.events import TrajectoryEvent

EventType = Literal[
    "llm_call",
    "tool_call",
    "tool_result",
    "plan_update",
    "retrieval",
    "human",
    "system",
]

REQUIRED_PAYLOAD_KEYS: dict[EventType, frozenset[str]] = {
    "llm_call": frozenset({"model_id"}),
    "tool_call": frozenset({"tool_name"}),
    "tool_result": frozenset({"tool_name", "success"}),
    "plan_update": frozenset({"plan_text"}),
    "retrieval": frozenset({"doc_ids"}),
    "human": frozenset({"content"}),
    "system": frozenset({"message"}),
}


def validate_event_payload(event: TrajectoryEvent) -> None:
    """Ensure payload contains required keys for the event type."""
    required = REQUIRED_PAYLOAD_KEYS.get(event.event_type)
    if required is None:
        msg = f"unknown event_type: {event.event_type!r}"
        raise SchemaValidationError(msg)
    missing = required - set(event.payload.keys())
    if missing:
        msg = (
            f"event_type {event.event_type!r} missing payload keys: "
            f"{sorted(missing)} (trace_id={event.trace_id}, step_index={event.step_index})"
        )
        raise SchemaValidationError(msg)


def validate_step_indices_monotonic(events: list[TrajectoryEvent]) -> None:
    """Require strictly increasing step_index values (0, 1, 2, ...)."""
    if not events:
        return
    indices = [event.step_index for event in events]
    if indices[0] != 0:
        msg = f"trajectory must start at step_index 0, got {indices[0]}"
        raise SchemaValidationError(msg)
    for prev, curr in zip(indices, indices[1:], strict=False):
        if curr != prev + 1:
            msg = f"step_index not monotonic: {prev} followed by {curr}"
            raise SchemaValidationError(msg)


def validate_payload_keys_raw(event_type: EventType, payload: dict[str, Any]) -> None:
    """Validate payload dict without constructing a full TrajectoryEvent."""
    required = REQUIRED_PAYLOAD_KEYS.get(event_type)
    if required is None:
        msg = f"unknown event_type: {event_type!r}"
        raise SchemaValidationError(msg)
    missing = required - set(payload.keys())
    if missing:
        msg = f"event_type {event_type!r} missing payload keys: {sorted(missing)}"
        raise SchemaValidationError(msg)
