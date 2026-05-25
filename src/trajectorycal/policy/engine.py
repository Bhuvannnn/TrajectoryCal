"""Threshold-based policy engine.

See docs/ARCHITECTURE.md §5.2 and configs/policy_default.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass

from trajectorycal.policy.actions import PolicyAction
from trajectorycal.policy.thresholds import PolicyThresholds
from trajectorycal.policy.verifiers import VerifierProtocol
from trajectorycal.schema.events import Trajectory


@dataclass(frozen=True)
class PolicyDecision:
    """Policy outcome for one scored trajectory."""

    action: PolicyAction
    reason: str


class PolicyEngine:
    """Map calibrated p_success to a runtime policy action."""

    def __init__(
        self,
        thresholds: PolicyThresholds,
        *,
        verifier: VerifierProtocol | None = None,
    ) -> None:
        self._thresholds = thresholds
        self._verifier = verifier

    @property
    def thresholds(self) -> PolicyThresholds:
        return self._thresholds

    def decide(
        self,
        p_success: float,
        *,
        trajectory: Trajectory | None = None,
    ) -> PolicyDecision:
        """Select policy action from p_success and optional verifier checks."""
        action, reason = self._action_for_score(p_success)

        if (
            action == PolicyAction.RUN_VERIFIER
            and trajectory is not None
            and self._verifier is not None
            and not self._verifier.verify(trajectory)
        ):
            verifier_reason = getattr(self._verifier, "failure_reason", "verifier failed")
            return PolicyDecision(
                action=PolicyAction.ESCALATE_HUMAN,
                reason=f"{reason}; {verifier_reason}",
            )

        return PolicyDecision(action=action, reason=reason)

    def _action_for_score(self, p_success: float) -> tuple[PolicyAction, str]:
        thresholds = self._thresholds
        if p_success >= thresholds.continue_min:
            return (
                PolicyAction.CONTINUE,
                f"p_success={p_success:.3f} >= continue_min={thresholds.continue_min:.3f}",
            )
        if p_success >= thresholds.request_data_min:
            return (
                PolicyAction.REQUEST_DATA,
                f"p_success={p_success:.3f} >= request_data_min={thresholds.request_data_min:.3f}",
            )
        if p_success >= thresholds.run_verifier_min:
            return (
                PolicyAction.RUN_VERIFIER,
                f"p_success={p_success:.3f} >= run_verifier_min={thresholds.run_verifier_min:.3f}",
            )
        if p_success >= thresholds.escalate_human_min:
            return (
                PolicyAction.ESCALATE_HUMAN,
                (
                    f"p_success={p_success:.3f} >= "
                    f"escalate_human_min={thresholds.escalate_human_min:.3f}"
                ),
            )
        return (
            PolicyAction.STOP,
            f"p_success={p_success:.3f} < escalate_human_min={thresholds.escalate_human_min:.3f}",
        )
