"""Reporting plot helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from trajectorycal.reporting.plots import (
    calibration_curve,
    feature_importance_bar_chart,
    reliability_diagram,
)


def test_reporting_plots_save_pngs(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=80)
    y_prob = np.clip(rng.normal(0.5, 0.2, size=80), 0.0, 1.0)

    rel = reliability_diagram(
        y_true,
        y_prob,
        output_path=tmp_path / "reliability_diagram.png",
    )
    cal = calibration_curve(
        y_true,
        y_prob,
        output_path=tmp_path / "calibration_curve.png",
    )
    imp = feature_importance_bar_chart(
        ["tc_feat_a", "tc_feat_b", "tc_feat_c"],
        [0.5, -0.3, 0.1],
        output_path=tmp_path / "feature_importance.png",
    )

    for path in (rel, cal, imp):
        assert path.exists()
        assert path.suffix == ".png"
        assert path.stat().st_size > 0
