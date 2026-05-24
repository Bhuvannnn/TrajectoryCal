"""Evaluate GAC bundle on OOD domain C without refitting (transfer protocol)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trajectorycal.calibration.dataset import (
    build_labeled_matrix,
    load_trajectories_from_dir,
)
from trajectorycal.calibration.metrics import compute_metrics
from trajectorycal.config.settings import Settings
from trajectorycal.features.synthetic import GAC_OOD_DOMAIN, write_gac_domain_datasets
from trajectorycal.gac.bundle import GACBundle


def main() -> None:
    parser = argparse.ArgumentParser(description="OOD evaluation on held-out domain")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Base directory containing synthetic_c/",
    )
    parser.add_argument("--ood-domain", type=str, default=GAC_OOD_DOMAIN)
    parser.add_argument("--model", type=Path, default=None, help="GAC bundle joblib path")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/ood_metrics.json"),
    )
    parser.add_argument("--per-domain", type=int, default=50, help="Generate domains if missing")
    args = parser.parse_args()

    settings = Settings()
    model_path = args.model or settings.model_path
    if not model_path.exists():
        msg = f"GAC bundle not found: {model_path}. Run scripts/train_calibrator.py first."
        raise SystemExit(msg)

    ood_dir = args.data_dir / args.ood_domain
    if not any(ood_dir.glob("*.json")):
        print(f"No OOD trajectories in {ood_dir}; generating GAC domain datasets...")
        write_gac_domain_datasets(args.data_dir, per_domain=args.per_domain)

    bundle = GACBundle.load(model_path)
    trajectories = load_trajectories_from_dir(ood_dir)
    matrix = build_labeled_matrix(trajectories)
    probs = bundle.predict_proba(matrix.X)
    metrics = compute_metrics(matrix.y, probs)

    report = {
        "ood_domain": args.ood_domain,
        "train_domains": bundle.train_domains,
        "feature_registry_version": bundle.feature_registry_version,
        "n_ood": int(len(matrix.y)),
        "transfer_protocol": "standardize_with_frozen_train_stats_then_predict_no_refit",
        "metrics": metrics,
        "score_range": {
            "min": float(probs.min()),
            "max": float(probs.max()),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"OOD domain={args.ood_domain} (trained on {bundle.train_domains})")
    print(f"ECE={metrics['ece']:.4f} Brier={metrics['brier']:.4f} AUROC={metrics['auroc']:.4f}")
    print(f"Scores in [{report['score_range']['min']:.4f}, {report['score_range']['max']:.4f}]")
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
