#!/usr/bin/env python3
"""Generate model card and figures from evaluation reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from trajectorycal.calibration.dataset import (
    build_labeled_matrix,
    load_trajectories_from_domain_dirs,
    train_val_split_by_trace_id,
)
from trajectorycal.calibration.evaluate import load_calibrator_for_eval, run_evaluation
from trajectorycal.config.settings import Settings
from trajectorycal.features.synthetic import GAC_OOD_DOMAIN, GAC_TRAIN_DOMAINS, write_gac_domain_datasets
from trajectorycal.gac.bundle import GACBundle, is_gac_bundle
from trajectorycal.reporting.clustering import cluster_failure_modes
from trajectorycal.reporting.drift import generate_drift_report
from trajectorycal.reporting.importance import top_feature_importance
from trajectorycal.reporting.model_card import ModelCardContext, load_metrics_json, write_model_card
from trajectorycal.reporting.plots import calibration_curve, feature_importance_bar_chart, reliability_diagram


def _ensure_metrics(
    metrics_path: Path,
    *,
    model_path: Path,
    data_dir: Path,
    figures_dir: Path,
) -> dict[str, object]:
    if metrics_path.exists():
        return load_metrics_json(metrics_path)

    from trajectorycal.calibration.dataset import load_trajectories_from_dir
    from trajectorycal.calibration.evaluate import save_metrics_report
    from trajectorycal.features.synthetic import write_synthetic_dataset

    if not any(data_dir.glob("**/*.json")):
        write_synthetic_dataset(data_dir / "synthetic", count=100)

    traj_dir = data_dir / "synthetic" if (data_dir / "synthetic").is_dir() else data_dir
    trajectories = load_trajectories_from_dir(traj_dir)
    matrix = build_labeled_matrix(trajectories)
    _, val_data = train_val_split_by_trace_id(matrix, val_fraction=0.2, seed=42)
    scorer = load_calibrator_for_eval(model_path)
    report = run_evaluation(val_data, scorer, figures_dir=figures_dir)
    save_metrics_report(report, metrics_path)
    return report


def _ensure_ood_metrics(
    ood_path: Path,
    *,
    model_path: Path,
    data_dir: Path,
) -> dict[str, object]:
    if ood_path.exists():
        return load_metrics_json(ood_path)

    from trajectorycal.calibration.metrics import compute_metrics

    ood_dir = data_dir / GAC_OOD_DOMAIN
    if not any(ood_dir.glob("*.json")):
        write_gac_domain_datasets(data_dir, per_domain=50)

    bundle = GACBundle.load(model_path)
    matrix = build_labeled_matrix(load_trajectories_from_domain_dirs(data_dir, [GAC_OOD_DOMAIN]))
    probs = bundle.predict_proba(matrix.X)
    report = {
        "ood_domain": GAC_OOD_DOMAIN,
        "train_domains": bundle.train_domains,
        "feature_registry_version": bundle.feature_registry_version,
        "n_ood": int(len(matrix.y)),
        "transfer_protocol": "standardize_with_frozen_train_stats_then_predict_no_refit",
        "metrics": compute_metrics(matrix.y, probs),
        "score_range": {"min": float(probs.min()), "max": float(probs.max())},
    }
    ood_path.parent.mkdir(parents=True, exist_ok=True)
    ood_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TrajectoryCal model card")
    parser.add_argument("--metrics", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--ood-metrics", type=Path, default=Path("reports/ood_metrics.json"))
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--md-out", type=Path, default=Path("reports/model_card.md"))
    parser.add_argument("--html-out", type=Path, default=Path("reports/model_card.html"))
    parser.add_argument("--drift-out", type=Path, default=Path("reports/drift_report.html"))
    args = parser.parse_args()

    settings = Settings()
    model_path = args.model or settings.model_path
    if not model_path.exists():
        msg = f"Model not found: {model_path}. Run scripts/train_calibrator.py first."
        raise SystemExit(msg)

    args.figures_dir.mkdir(parents=True, exist_ok=True)

    metrics = _ensure_metrics(
        args.metrics,
        model_path=model_path,
        data_dir=args.data_dir,
        figures_dir=args.figures_dir,
    )
    ood_metrics = _ensure_ood_metrics(args.ood_metrics, model_path=model_path, data_dir=args.data_dir)

    if not is_gac_bundle(model_path):
        msg = "Model card generation requires a GACBundle artifact."
        raise SystemExit(msg)

    bundle = GACBundle.load(model_path)

    train_traj = load_trajectories_from_domain_dirs(args.data_dir, list(GAC_TRAIN_DOMAINS))
    if not train_traj:
        write_gac_domain_datasets(args.data_dir, per_domain=50)
        train_traj = load_trajectories_from_domain_dirs(args.data_dir, list(GAC_TRAIN_DOMAINS))

    train_matrix = build_labeled_matrix(train_traj)
    _, val_data = train_val_split_by_trace_id(train_matrix, val_fraction=0.2, seed=42)
    val_probs = bundle.predict_proba(val_data.X)

    rel_path = reliability_diagram(
        val_data.y,
        val_probs,
        output_path=args.figures_dir / "reliability_diagram.png",
    )
    cal_path = calibration_curve(
        val_data.y,
        val_probs,
        output_path=args.figures_dir / "calibration_curve.png",
    )

    importance = top_feature_importance(bundle, top_k=10)
    imp_names = [name for name, _ in importance]
    imp_values = [value for _, value in importance]
    imp_path = feature_importance_bar_chart(
        imp_names,
        imp_values,
        output_path=args.figures_dir / "feature_importance.png",
    )

    X_std = bundle.standardizer.transform(train_matrix.X)
    clusters = cluster_failure_modes(X_std, train_matrix.y, n_clusters=5)
    cluster_summary = {
        "cluster_sizes": clusters.cluster_sizes,
        "failure_rate_by_cluster": clusters.failure_rate_by_cluster,
    }

    ood_traj = load_trajectories_from_domain_dirs(args.data_dir, [GAC_OOD_DOMAIN])
    ood_matrix = build_labeled_matrix(ood_traj)
    train_df = pd.DataFrame(train_matrix.X, columns=train_matrix.feature_names)
    ood_df = pd.DataFrame(ood_matrix.X, columns=ood_matrix.feature_names)
    drift_path = generate_drift_report(train_df, ood_df, output_path=args.drift_out)

    def _rel(path: Path) -> str:
        try:
            return str(path.relative_to(Path.cwd()))
        except ValueError:
            return str(path)

    figure_paths = [_rel(rel_path), _rel(cal_path), _rel(imp_path)]

    ctx = ModelCardContext(
        metrics=metrics,
        ood_metrics=ood_metrics,
        feature_importance=importance,
        cluster_summary=cluster_summary,
        figure_paths=figure_paths,
        drift_html_path=str(drift_path),
    )
    md_path, html_path = write_model_card(ctx, md_path=args.md_out, html_path=args.html_out)

    print(f"Wrote {md_path.resolve()}")
    print(f"Wrote {html_path.resolve()}")
    print(f"Figures: {', '.join(figure_paths)}")
    print(f"Drift report: {drift_path.resolve()}")


if __name__ == "__main__":
    main()
