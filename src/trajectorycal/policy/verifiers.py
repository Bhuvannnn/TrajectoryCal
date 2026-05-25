"""Demo verifiers invoked by the policy engine."""

from __future__ import annotations

from typing import Protocol

from trajectorycal.schema.events import Trajectory


class VerifierProtocol(Protocol):
    """Optional post-policy verification hook."""

    def verify(self, trajectory: Trajectory) -> bool:
        """Return True when the trajectory passes verification."""
        ...


class RuleBasedVerifier:
    """Flag trajectories with high tool error rate (demo verifier)."""

    def __init__(self, *, tool_error_rate_threshold: float = 0.5) -> None:
        self._threshold = tool_error_rate_threshold

    def verify(self, trajectory: Trajectory) -> bool:
        """Return False when tool_error_rate exceeds the configured threshold."""
        rate = _tool_error_rate(trajectory)
        return rate <= self._threshold

    @property
    def failure_reason(self) -> str:
        return (
            f"tool_error_rate exceeds threshold ({self._threshold:.2f}); "
            "rule-based verifier flagged trajectory"
        )


def _tool_error_rate(trajectory: Trajectory) -> float:
    tool_results = [
        event for event in trajectory.events if event.event_type == "tool_result"
    ]
    if not tool_results:
        return 0.0
    failures = sum(1 for event in tool_results if not event.payload.get("success", True))
    return failures / len(tool_results)
