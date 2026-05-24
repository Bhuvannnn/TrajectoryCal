"""Golden trajectory → expected feature dict."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trajectorycal.features.extractor import FeatureExtractor
from trajectorycal.features.registry import load_feature_registry
from trajectorycal.schema.events import Trajectory, TrajectoryEvent

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _load_trajectory(name: str) -> Trajectory:
    raw = json.loads((FIXTURES / "events" / f"{name}.json").read_text(encoding="utf-8"))
    events = [TrajectoryEvent.model_validate(e) for e in raw["events"]]
    return Trajectory(
        trace_id=raw["trace_id"],
        events=events,
        label_success=raw.get("label_success"),
        domain=raw.get("domain", "default"),
    )


def _load_expected_features(name: str) -> dict[str, float]:
    raw = json.loads((FIXTURES / "features" / f"{name}_features.json").read_text(encoding="utf-8"))
    return {str(k): float(v) for k, v in raw["features"].items()}


def test_registry_has_at_least_twelve_features() -> None:
    registry = load_feature_registry()
    enabled = list(registry.enabled())
    assert len(enabled) >= 12


@pytest.mark.parametrize(
    ("trajectory_name",),
    [
        ("minimal_trace",),
    ],
)
def test_golden_features(trajectory_name: str) -> None:
    trajectory = _load_trajectory(trajectory_name)
    expected = _load_expected_features(trajectory_name)
    extractor = FeatureExtractor()
    result = extractor.extract(trajectory)
    assert result.trace_id == trajectory.trace_id
    assert result.version == "v1"
    assert set(result.features.keys()) == set(expected.keys())
    for key, value in expected.items():
        assert result.features[key] == pytest.approx(value, abs=1e-2), key
