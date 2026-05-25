"""Streaming trajectory builder (validates ordering before persist).

See docs/DESIGN_PATTERNS.md §1.5 and docs/ARCHITECTURE.md §5.2.
"""

from __future__ import annotations

from trajectorycal.errors import SchemaValidationError
from trajectorycal.schema.events import Trajectory, TrajectoryEvent
from trajectorycal.schema.validators import validate_step_indices_monotonic


class TrajectoryBuilder:
    """Accumulate events for one trace_id with monotonic step validation."""

    def __init__(
        self,
        trace_id: str,
        *,
        domain: str = "default",
        label_success: bool | None = None,
    ) -> None:
        self._trace_id = trace_id
        self._domain = domain
        self._label_success = label_success
        self._events: list[TrajectoryEvent] = []

    @property
    def trace_id(self) -> str:
        return self._trace_id

    @property
    def event_count(self) -> int:
        return len(self._events)

    def append(self, event: TrajectoryEvent) -> None:
        """Append one event after validating trace_id and step ordering."""
        if event.trace_id != self._trace_id:
            msg = (
                f"event trace_id {event.trace_id!r} does not match builder "
                f"trace_id {self._trace_id!r}"
            )
            raise SchemaValidationError(msg)

        if self._events:
            expected = self._events[-1].step_index + 1
            if event.step_index != expected:
                msg = (
                    f"expected step_index {expected}, got {event.step_index} "
                    f"(trace_id={self._trace_id})"
                )
                raise SchemaValidationError(msg)
        elif event.step_index != 0:
            msg = f"trajectory must start at step_index 0, got {event.step_index}"
            raise SchemaValidationError(msg)

        self._events.append(event)

    def extend(self, events: list[TrajectoryEvent]) -> None:
        """Append multiple events in order."""
        for event in events:
            self.append(event)

    def finalize(self) -> Trajectory:
        """Build a validated Trajectory aggregate."""
        if not self._events:
            msg = f"cannot finalize empty trajectory (trace_id={self._trace_id})"
            raise SchemaValidationError(msg)
        validate_step_indices_monotonic(self._events)
        return Trajectory(
            trace_id=self._trace_id,
            events=list(self._events),
            label_success=self._label_success,
            domain=self._domain,
        )
