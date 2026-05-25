"""Adapter ports for framework → TrajectoryEvent translation.

See docs/ARCHITECTURE.md §13.
"""

from __future__ import annotations

from typing import Protocol

from trajectorycal.schema.events import TrajectoryEvent


class EventCollector(Protocol):
    """Sink for emitted trajectory events (HTTP API or in-memory)."""

    def send(self, event: TrajectoryEvent) -> None:
        """Persist or forward one event."""
        ...


class BaseAdapter(Protocol):
    """Translate framework callbacks into TrajectoryEvent emissions."""

    @property
    def trace_id(self) -> str:
        """Active trace identifier."""
        ...

    def emit(self, event: TrajectoryEvent) -> None:
        """Emit one validated event to the collector."""
        ...
