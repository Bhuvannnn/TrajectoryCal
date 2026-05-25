"""Model card figures: calibration and feature importance.

See docs/PROMPTS.md Phase 7.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt


def _bin_calibration(
    y_true: npt.NDArray[np.integer],
    y_prob: npt.NDArray[np.floating],
    *,
    n_bins: int = 15,
) -> tuple[list[float], list[float], list[int]]:
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers: list[float] = []
    accuracies: list[float] = []
    counts: list[int] = []
    for index in range(n_bins):
        low = bin_edges[index]
        high = bin_edges[index + 1]
        if index < n_bins - 1:
            mask = (y_prob >= low) & (y_prob < high)
        else:
            mask = (y_prob >= low) & (y_prob <= high)
        count = int(mask.sum())
        if count == 0:
            continue
        centers.append((low + high) / 2.0)
        accuracies.append(float(y_true[mask].mean()))
        counts.append(count)
    return centers, accuracies, counts


def reliability_diagram(
    y_true: npt.ArrayLike,
    y_prob: npt.ArrayLike,
    *,
    n_bins: int = 15,
    title: str = "Reliability diagram",
    output_path: Path | None = None,
) -> Path:
    """Save reliability diagram PNG; return path written."""
    labels = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    centers, accuracies, _ = _bin_calibration(labels, probs, n_bins=n_bins)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    if centers:
        ax.plot(centers, accuracies, marker="o", label="Model")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    fig.tight_layout()

    if output_path is None:
        output_path = Path("reports/figures/reliability_diagram.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def calibration_curve(
    y_true: npt.ArrayLike,
    y_prob: npt.ArrayLike,
    *,
    n_bins: int = 15,
    title: str = "Calibration gap by bin",
    output_path: Path | None = None,
) -> Path:
    """Bar chart of |accuracy - confidence| per probability bin."""
    labels = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    centers, accuracies, counts = _bin_calibration(labels, probs, n_bins=n_bins)

    gaps = [abs(acc - center) for center, acc in zip(centers, accuracies, strict=True)]

    fig, ax = plt.subplots(figsize=(7, 4))
    if centers:
        ax.bar(centers, gaps, width=1.0 / n_bins * 0.9, align="center", label="|acc - conf|")
        ax2 = ax.twinx()
        ax2.plot(centers, counts, color="orange", marker="x", linestyle="--", label="Count")
        ax2.set_ylabel("Bin count")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Calibration gap")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    fig.tight_layout()

    if output_path is None:
        output_path = Path("reports/figures/calibration_curve.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def feature_importance_bar_chart(
    feature_names: list[str],
    importances: list[float],
    *,
    top_k: int = 10,
    title: str = "Top feature importances (|coef|)",
    output_path: Path | None = None,
) -> Path:
    """Horizontal bar chart of top-k feature importances."""
    pairs = sorted(
        zip(feature_names, importances, strict=True),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:top_k]
    names = [name for name, _ in pairs]
    values = [value for _, value in pairs]

    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(names))))
    y_pos = np.arange(len(names))
    colors = ["#2a6f97" if value >= 0 else "#e76f51" for value in values]
    ax.barh(y_pos, values, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Logistic coefficient")
    ax.set_title(title)
    fig.tight_layout()

    if output_path is None:
        output_path = Path("reports/figures/feature_importance.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path
