"""Trajectory store port (hexagonal architecture).

See docs/ARCHITECTURE.md §9.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from pydantic import BaseModel

from trajectorycal.schema.events import Trajectory, TrajectoryEvent


class RunSummary(BaseModel):
    """Summary row for list_runs."""

    trace_id: str
    run_id: str
    domain: str
    label_success: bool | None
    event_count: int
    created_at: datetime


class TrajectoryStore(Protocol):
    """Persist and query trajectory events."""

    def append_event(self, event: TrajectoryEvent) -> None:
        """Append one event; reject duplicate step_index for the same trace."""
        ...

    def get_trajectory(self, trace_id: str) -> Trajectory | None:
        """Load full trajectory or None if unknown."""
        ...

    def list_runs(self, *, limit: int = 100, offset: int = 0) -> list[RunSummary]:
        """List stored runs ordered by created_at descending."""
        ...
