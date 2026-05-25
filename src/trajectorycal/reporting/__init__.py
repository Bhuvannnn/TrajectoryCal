"""Model cards, plots, clustering, and drift reports."""

from __future__ import annotations

from trajectorycal.reporting.clustering import ClusterSummary, cluster_failure_modes
from trajectorycal.reporting.model_card import (
    ModelCardContext,
    render_model_card_md,
    write_model_card,
)
from trajectorycal.reporting.plots import (
    calibration_curve,
    feature_importance_bar_chart,
    reliability_diagram,
)

__all__ = [
    "ClusterSummary",
    "ModelCardContext",
    "calibration_curve",
    "cluster_failure_modes",
    "feature_importance_bar_chart",
    "reliability_diagram",
    "render_model_card_md",
    "write_model_card",
]
