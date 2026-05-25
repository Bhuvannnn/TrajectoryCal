"""Model card rendering from fixture metrics."""

from __future__ import annotations

import json
from pathlib import Path

from trajectorycal.reporting.model_card import (
    ModelCardContext,
    render_model_card_html,
    render_model_card_md,
)


def test_model_card_renders_from_fixture_metrics() -> None:
    fixture = (
        Path(__file__).resolve().parents[1] / "fixtures" / "metrics" / "sample_metrics.json"
    )
    metrics = json.loads(fixture.read_text(encoding="utf-8"))
    ctx = ModelCardContext(
        metrics=metrics,
        ood_metrics={
            "ood_domain": "synthetic_c",
            "train_domains": ["synthetic_a", "synthetic_b"],
            "metrics": {"ece": 0.1, "brier": 0.15, "auroc": 0.88},
        },
        feature_importance=[("tc_feat_tool_error_rate", -0.42), ("tc_feat_step_count", 0.21)],
        figure_paths=["reports/figures/reliability_diagram.png"],
    )

    md = render_model_card_md(ctx)
    html = render_model_card_html(ctx)

    assert "# TrajectoryCal Model Card" in md
    assert "## Intended use" in md
    assert "## Metrics (validation)" in md
    assert "## Baselines" in md
    assert "## Limitations" in md
    assert "logistic_calibrator" in md
    assert "tc_feat_tool_error_rate" in md
    assert "0.0800" in md or "0.08" in md

    assert "<html>" in html
    assert "TrajectoryCal Model Card" in html
