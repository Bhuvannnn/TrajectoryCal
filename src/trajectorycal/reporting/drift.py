"""Evidently drift report: train vs OOD feature distributions."""

from __future__ import annotations

from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]


def generate_drift_report(
    train_features: pd.DataFrame,
    ood_features: pd.DataFrame,
    *,
    output_path: Path | None = None,
) -> Path:
    """Compare train and OOD feature DataFrames; write HTML report."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=train_features, current_data=ood_features)

    if output_path is None:
        output_path = Path("reports/drift_report.html")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_path))
    return output_path


def drift_html_snippet(html_path: Path, *, max_chars: int = 8000) -> str:
    """Return a truncated HTML snippet for embedding in the model card."""
    if not html_path.exists():
        return "<p>Drift report not generated.</p>"
    content = html_path.read_text(encoding="utf-8")
    if len(content) <= max_chars:
        return content
    return content[:max_chars] + "\n<!-- truncated -->\n"
