"""Calibration and discrimination metrics.

ECE uses 15 equal-width bins per Guo et al. 2017 (see docs/TECH_STACK.md).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from sklearn.metrics import brier_score_loss, roc_auc_score


def expected_calibration_error(
    y_true: npt.ArrayLike,
    y_prob: npt.ArrayLike,
    *,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error with equal-width bins on [0, 1].

    ECE = sum_b (|B_b| / n) * |acc(B_b) - conf(B_b)|
    """
    labels = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    if labels.shape != probs.shape:
        msg = "y_true and y_prob must have the same shape"
        raise ValueError(msg)
    if len(labels) == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for index in range(n_bins):
        low = bin_edges[index]
        high = bin_edges[index + 1]
        if index < n_bins - 1:
            mask = (probs >= low) & (probs < high)
        else:
            mask = (probs >= low) & (probs <= high)
        if not np.any(mask):
            continue
        bin_acc = float(labels[mask].mean())
        bin_conf = float(probs[mask].mean())
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def brier_score(
    y_true: npt.ArrayLike,
    y_prob: npt.ArrayLike,
) -> float:
    """Brier score (mean squared error of probabilities)."""
    return float(brier_score_loss(y_true, y_prob))


def auroc(
    y_true: npt.ArrayLike,
    y_prob: npt.ArrayLike,
) -> float:
    """Area under ROC curve; returns 0.5 if only one class present."""
    labels = np.asarray(y_true, dtype=np.int64)
    if len(np.unique(labels)) < 2:
        return 0.5
    return float(roc_auc_score(labels, y_prob))


def compute_metrics(
    y_true: npt.ArrayLike,
    y_prob: npt.ArrayLike,
    *,
    n_bins: int = 15,
) -> dict[str, float]:
    """Return ECE, Brier, and AUROC for one scorer."""
    return {
        "ece": expected_calibration_error(y_true, y_prob, n_bins=n_bins),
        "brier": brier_score(y_true, y_prob),
        "auroc": auroc(y_true, y_prob),
    }
