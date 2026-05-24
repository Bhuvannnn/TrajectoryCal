"""Domain and infrastructure exceptions."""

from __future__ import annotations


class TrajectoryCalError(Exception):
    """Base exception for TrajectoryCal."""


class SchemaValidationError(TrajectoryCalError):
    """Invalid trajectory event or trajectory aggregate."""


class StoreError(TrajectoryCalError):
    """Trajectory persistence error."""
