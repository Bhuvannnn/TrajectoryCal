"""Calibration models, metrics, and training."""

from __future__ import annotations

from trajectorycal.calibration.baselines import LastStepBaseline, StepCountHeuristic
from trajectorycal.calibration.logistic import LogisticCalibrator, load_calibrator
from trajectorycal.calibration.metrics import (
    auroc,
    brier_score,
    compute_metrics,
    expected_calibration_error,
)
from trajectorycal.calibration.protocol import CalibratorProtocol
from trajectorycal.calibration.train import train_calibrator

__all__ = [
    "CalibratorProtocol",
    "LastStepBaseline",
    "LogisticCalibrator",
    "StepCountHeuristic",
    "auroc",
    "brier_score",
    "compute_metrics",
    "expected_calibration_error",
    "load_calibrator",
    "train_calibrator",
]
