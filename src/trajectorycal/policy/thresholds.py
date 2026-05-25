"""Policy threshold configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from trajectorycal.config.paths import configs_dir
from trajectorycal.config.settings import Settings

DEFAULT_POLICY_PATH = configs_dir() / "policy_default.yaml"


@dataclass(frozen=True)
class PolicyThresholds:
    """Minimum p_success for each policy tier (highest tier wins)."""

    continue_min: float = 0.65
    request_data_min: float = 0.50
    run_verifier_min: float = 0.35
    escalate_human_min: float = 0.15


def load_policy_thresholds(
    settings: Settings | None = None,
    *,
    path: Path | None = None,
) -> PolicyThresholds:
    """Load thresholds from YAML, with env overrides from Settings."""
    config_path = path or DEFAULT_POLICY_PATH
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    thresholds_raw = raw.get("thresholds", {})

    continue_min = float(thresholds_raw.get("continue_min", 0.65))
    request_data_min = float(thresholds_raw.get("request_data_min", 0.50))
    run_verifier_min = float(thresholds_raw.get("run_verifier_min", 0.35))
    escalate_human_min = float(thresholds_raw.get("escalate_human_min", 0.15))

    if settings is not None:
        run_verifier_min = settings.escalate_threshold
        escalate_human_min = settings.stop_threshold

    return PolicyThresholds(
        continue_min=continue_min,
        request_data_min=request_data_min,
        run_verifier_min=run_verifier_min,
        escalate_human_min=escalate_human_min,
    )
