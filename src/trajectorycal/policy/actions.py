"""Runtime policy actions.

See docs/ARCHITECTURE.md §8 and configs/policy_default.yaml.
"""

from __future__ import annotations

from enum import StrEnum


class PolicyAction(StrEnum):
    """Action emitted after calibration scoring."""

    CONTINUE = "continue"
    REQUEST_DATA = "request_data"
    RUN_VERIFIER = "run_verifier"
    ESCALATE_HUMAN = "escalate_human"
    STOP = "stop"
