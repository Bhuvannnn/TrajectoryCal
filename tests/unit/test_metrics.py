"""Calibration metrics unit tests."""

from __future__ import annotations

import numpy as np
import pytest

from trajectorycal.calibration.metrics import (
    auroc,
    brier_score,
    compute_metrics,
    expected_calibration_error,
)


def test_ece_toy_two_bins() -> None:
    """Hand-checked ECE with 2 equal-width bins (n_bins=2)."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.1, 0.9, 0.9])
    # Bin [0, 0.5): acc=0, conf=0.1, weight=0.5 -> 0.05
    # Bin [0.5, 1]: acc=1, conf=0.9, weight=0.5 -> 0.05
    ece = expected_calibration_error(y_true, y_prob, n_bins=2)
    assert ece == pytest.approx(0.1, abs=1e-9)


def test_ece_perfect_calibration() -> None:
    """Predictions match labels → ECE near 0."""
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_prob = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    ece = expected_calibration_error(y_true, y_prob, n_bins=5)
    assert ece == pytest.approx(0.0, abs=1e-9)


def test_brier_and_auroc() -> None:
    y_true = np.array([0, 1, 1, 0])
    y_prob = np.array([0.2, 0.8, 0.7, 0.3])
    assert brier_score(y_true, y_prob) == pytest.approx(0.065, abs=1e-2)
    assert auroc(y_true, y_prob) == pytest.approx(1.0, abs=1e-9)


def test_compute_metrics_keys() -> None:
    metrics = compute_metrics([0, 1], [0.1, 0.9])
    assert set(metrics.keys()) == {"ece", "brier", "auroc"}
