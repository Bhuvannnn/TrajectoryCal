"""Evaluation helpers for calibrators and baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from trajectorycal.calibration.baselines import LastStepBaseline, StepCountHeuristic
from trajectorycal.calibration.dataset import LabeledFeatureMatrix
from trajectorycal.calibration.logistic import LogisticCalibrator
from trajectorycal.calibration.metrics import compute_metrics
from trajectorycal.calibration.plots import reliability_diagram
from trajectorycal.calibration.protocol import CalibratorProtocol
from trajectorycal.gac.bundle import GACBundle


def evaluate_scorer(
    name: str,
    y_true: Any,
    y_prob: Any,
) -> dict[str, Any]:
    metrics = compute_metrics(y_true, y_prob)
    return {"name": name, **metrics}


def _predict_calibrator(
    val_data: LabeledFeatureMatrix,
    scorer: CalibratorProtocol | GACBundle,
) -> Any:
    if isinstance(scorer, GACBundle):
        return scorer.predict_proba(val_data.X)
    return scorer.predict_proba(val_data.X)


def run_evaluation(
    val_data: LabeledFeatureMatrix,
    calibrator: CalibratorProtocol | GACBundle,
    *,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate calibrator and baselines on validation data."""
    y_val = val_data.y
    cal_probs = _predict_calibrator(val_data, calibrator)

    last_step = LastStepBaseline()
    step_count = StepCountHeuristic()
    last_probs = last_step.predict_proba_trajectories(val_data.trajectories)
    step_probs = step_count.predict_proba_trajectories(val_data.trajectories)

    scorers = [
        evaluate_scorer("logistic_calibrator", y_val, cal_probs),
        evaluate_scorer("last_step_baseline", y_val, last_probs),
        evaluate_scorer("step_count_heuristic", y_val, step_probs),
    ]

    cal_ece = scorers[0]["ece"]
    last_ece = scorers[1]["ece"]
    ece_improvement_pct: float | None = None
    if last_ece > 0:
        ece_improvement_pct = ((last_ece - cal_ece) / last_ece) * 100.0

    fig_dir = figures_dir or Path("reports/figures")
    diagram_path = reliability_diagram(
        y_val,
        cal_probs,
        title="Logistic calibrator reliability",
        output_path=fig_dir / "reliability_diagram.png",
    )

    return {
        "n_val": int(len(y_val)),
        "feature_names": val_data.feature_names,
        "scorers": scorers,
        "ece_improvement_vs_last_step_pct": ece_improvement_pct,
        "reliability_diagram": str(diagram_path),
    }


def save_metrics_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def load_calibrator_for_eval(path: Path) -> LogisticCalibrator | GACBundle:
    from trajectorycal.gac.bundle import is_gac_bundle

    if is_gac_bundle(path):
        return GACBundle.load(path)
    return LogisticCalibrator.load(path)
