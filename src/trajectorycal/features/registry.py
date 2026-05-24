"""Feature registry loaded from configs/features_v1.yaml.

See docs/ARCHITECTURE.md §6 and docs/DESIGN_PATTERNS.md §1.4.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from trajectorycal.features.definitions import (
    CONFIDENCE_FEATURE_NAMES,
    FEATURE_COMPUTE_FNS,
    FeatureFn,
    feat_conf_mean,
    feat_conf_slope,
    feat_conf_std,
    feat_logprob_volatility_mean,
)
from trajectorycal.features.proxies import ConfidenceProxy
from trajectorycal.schema.events import TrajectoryEvent

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FEATURES_PATH = _REPO_ROOT / "configs" / "features_v1.yaml"


@dataclass(frozen=True)
class FeatureSpec:
    """One registered feature."""

    name: str
    group: str
    enabled: bool
    compute: FeatureFn


class FeatureRegistry:
    """Versioned feature registry backed by YAML."""

    def __init__(self, version: str, specs: list[FeatureSpec]) -> None:
        self._version = version
        self._specs = specs

    @property
    def version(self) -> str:
        return self._version

    def specs(self) -> list[FeatureSpec]:
        return list(self._specs)

    def enabled(self) -> Iterator[FeatureSpec]:
        yield from (spec for spec in self._specs if spec.enabled)

    def compute_all(
        self,
        events: list[TrajectoryEvent],
        *,
        proxy: ConfidenceProxy | None = None,
    ) -> dict[str, float]:
        impl = proxy or ConfidenceProxy()
        out: dict[str, float] = {}
        for spec in self.enabled():
            if spec.name in CONFIDENCE_FEATURE_NAMES:
                out[spec.name] = _compute_confidence_feature(spec.name, events, impl)
            else:
                out[spec.name] = spec.compute(events)
        return out


def _compute_confidence_feature(
    name: str,
    events: list[TrajectoryEvent],
    proxy: ConfidenceProxy,
) -> float:
    if name == "tc_feat_conf_mean":
        return feat_conf_mean(events, proxy)
    if name == "tc_feat_conf_std":
        return feat_conf_std(events, proxy)
    if name == "tc_feat_conf_slope":
        return feat_conf_slope(events, proxy)
    if name == "tc_feat_logprob_volatility_mean":
        return feat_logprob_volatility_mean(events, proxy)
    msg = f"unknown confidence feature: {name}"
    raise KeyError(msg)


def load_feature_registry(path: Path | None = None) -> FeatureRegistry:
    """Load registry from YAML; default path is configs/features_v1.yaml."""
    config_path = path or DEFAULT_FEATURES_PATH
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    version = str(raw.get("version", "v1"))
    entries = raw.get("features", [])
    specs: list[FeatureSpec] = []
    for entry in entries:
        name = str(entry["name"])
        compute = FEATURE_COMPUTE_FNS.get(name)
        if compute is None and name not in CONFIDENCE_FEATURE_NAMES:
            msg = f"no compute function for feature {name!r}"
            raise KeyError(msg)
        if compute is None:
            compute = feat_conf_mean  # placeholder; confidence path used in compute_all
        specs.append(
            FeatureSpec(
                name=name,
                group=str(entry.get("group", "unknown")),
                enabled=bool(entry.get("enabled", True)),
                compute=compute,
            )
        )
    return FeatureRegistry(version=version, specs=specs)
