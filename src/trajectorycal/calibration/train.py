"""Calibrator training utilities."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from trajectorycal.calibration.logistic import LogisticCalibrator


def train_calibrator(
    X_train: npt.NDArray[np.floating],
    y_train: npt.NDArray[np.integer],
    X_val: npt.NDArray[np.floating],
    y_val: npt.NDArray[np.integer],
    *,
    feature_names: list[str] | None = None,
    use_isotonic: bool = True,
    C: float = 1.0,
    random_state: int = 42,
) -> LogisticCalibrator:
    """Train L1 logistic regression; optionally fit isotonic calibration on validation scores."""
    calibrator = LogisticCalibrator(C=C, random_state=random_state)
    calibrator.fit(X_train, y_train, feature_names=feature_names)
    if use_isotonic and len(X_val) > 0 and len(np.unique(y_val)) > 1:
        val_scores = calibrator.predict_proba(X_val)
        calibrator.fit_isotonic(val_scores, y_val)
    return calibrator
