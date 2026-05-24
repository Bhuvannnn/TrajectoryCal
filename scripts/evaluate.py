"""Evaluate calibrator vs baselines; write reports/metrics.json."""

from __future__ import annotations

import argparse
from pathlib import Path

from trajectorycal.calibration.dataset import (
    build_labeled_matrix,
    load_trajectories_from_dir,
    train_val_split_by_trace_id,
)
from trajectorycal.calibration.evaluate import (
    load_calibrator_for_eval,
    run_evaluation,
    save_metrics_report,
)
from trajectorycal.config.settings import Settings
from trajectorycal.features.synthetic import write_synthetic_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate calibration metrics")
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--model", type=Path, default=None, help="Calibrator joblib path")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/metrics.json"),
        help="Metrics JSON output path",
    )
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=100, help="Generate if data dir empty")
    args = parser.parse_args()

    settings = Settings()
    model_path = args.model or settings.model_path

    if not model_path.exists():
        msg = f"Model not found: {model_path}. Run scripts/train_calibrator.py first."
        raise SystemExit(msg)

    data_dir = args.data_dir
    if not any(data_dir.glob("*.json")):
        print(f"No trajectories in {data_dir}; generating {args.count} synthetic runs...")
        write_synthetic_dataset(data_dir, args.count)

    trajectories = load_trajectories_from_dir(data_dir)
    matrix = build_labeled_matrix(trajectories)
    _, val_data = train_val_split_by_trace_id(matrix, val_fraction=args.val_fraction, seed=args.seed)

    calibrator = load_calibrator_for_eval(model_path)
    report = run_evaluation(val_data, calibrator, figures_dir=args.figures_dir)
    save_metrics_report(report, args.output)

    for scorer in report["scorers"]:
        print(
            f"{scorer['name']}: ECE={scorer['ece']:.4f} "
            f"Brier={scorer['brier']:.4f} AUROC={scorer['auroc']:.4f}"
        )
    improvement = report.get("ece_improvement_vs_last_step_pct")
    if improvement is not None:
        print(f"ECE improvement vs last-step baseline: {improvement:.1f}%")
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
