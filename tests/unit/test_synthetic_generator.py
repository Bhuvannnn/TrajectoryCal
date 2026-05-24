"""Synthetic trajectory generator tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trajectorycal.features.synthetic import (
    FAILURE_MODES,
    generate_trajectory,
    label_for_mode,
    write_synthetic_dataset,
)


@pytest.mark.parametrize("mode", FAILURE_MODES)
def test_label_matches_failure_mode(mode: str) -> None:
    trajectory = generate_trajectory(f"trace-{mode}", mode)  # type: ignore[arg-type]
    assert trajectory.label_success is label_for_mode(mode)  # type: ignore[arg-type]


def test_tool_failure_trajectory_has_failed_result() -> None:
    trajectory = generate_trajectory("trace-tf", "tool_failure")
    failures = [
        e
        for e in trajectory.events
        if e.event_type == "tool_result" and not e.payload.get("success")
    ]
    assert failures
    assert trajectory.label_success is False


def test_high_contradiction_has_nonzero_contradiction_feature() -> None:
    from trajectorycal.features.extractor import FeatureExtractor

    trajectory = generate_trajectory("trace-contra", "high_contradiction")
    features = FeatureExtractor().extract(trajectory).features
    assert features["tc_feat_contradiction_score"] > 0.0


def test_write_synthetic_dataset_count(tmp_path: Path) -> None:
    paths = write_synthetic_dataset(tmp_path, count=100)
    assert len(paths) == 100
    assert all(path.exists() for path in paths)
    sample = json.loads(paths[0].read_text(encoding="utf-8"))
    assert "events" in sample
    assert sample["label_success"] in (True, False)
