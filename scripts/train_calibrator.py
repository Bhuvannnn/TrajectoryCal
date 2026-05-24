"""Train GAC bundle (standardizer + calibrator) on multi-domain synthetic data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trajectorycal.calibration.dataset import (
    build_labeled_matrix,
    load_trajectories_from_domain_dirs,
    train_val_split_by_trace_id,
)
from trajectorycal.config.settings import Settings
from trajectorycal.features.synthetic import GAC_TRAIN_DOMAINS, write_gac_domain_datasets, write_synthetic_dataset
from trajectorycal.gac.train import train_gac_bundle


def _ensure_gac_data(base_dir: Path, per_domain: int) -> None:
    for domain in (*GAC_TRAIN_DOMAINS, "synthetic_c"):
        domain_dir = base_dir / domain
        if not any(domain_dir.glob("*.json")):
            write_gac_domain_datasets(base_dir, per_domain=per_domain)
            return
    if not any(base_dir.glob("**/*.json")):
        write_gac_domain_datasets(base_dir, per_domain=per_domain)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GAC bundle (standardizer + calibrator)")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Base directory with synthetic_a/, synthetic_b/, synthetic_c/",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output joblib path (default: TRAJECTORYCAL_MODEL_PATH)",
    )
    parser.add_argument("--per-domain", type=int, default=50, help="Trajectories per domain if generating")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-isotonic", action="store_true", help="Disable isotonic calibration")
    parser.add_argument(
        "--legacy-flat",
        action="store_true",
        help="Use flat data/synthetic/ layout (Phase 3) instead of domain splits",
    )
    args = parser.parse_args()

    settings = Settings()
    output_path = args.output or settings.model_path

    if args.legacy_flat:
        data_dir = args.data_dir if args.data_dir.name != "data" else Path("data/synthetic")
        if not any(data_dir.glob("*.json")):
            write_synthetic_dataset(data_dir, count=args.per_domain * 2)
        from trajectorycal.calibration.dataset import load_trajectories_from_dir

        trajectories = load_trajectories_from_dir(data_dir)
        train_domains = ["synthetic"]
    else:
        base_dir = args.data_dir
        _ensure_gac_data(base_dir, args.per_domain)
        trajectories = load_trajectories_from_domain_dirs(base_dir, list(GAC_TRAIN_DOMAINS))
        train_domains = list(GAC_TRAIN_DOMAINS)

    matrix = build_labeled_matrix(trajectories)
    train_data, val_data = train_val_split_by_trace_id(
        matrix,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    bundle = train_gac_bundle(
        train_data.X,
        train_data.y,
        val_data.X,
        val_data.y,
        feature_names=train_data.feature_names,
        train_domains=train_domains,
        use_isotonic=not args.no_isotonic,
        random_state=args.seed,
    )
    bundle.save(output_path)

    meta = {
        "model_path": str(output_path.resolve()),
        "artifact_type": "GACBundle",
        "train_domains": train_domains,
        "feature_registry_version": bundle.feature_registry_version,
        "n_train": int(len(train_data.y)),
        "n_val": int(len(val_data.y)),
        "raw_feature_names": train_data.feature_names,
        "model_feature_names": bundle.calibrator.feature_names,
    }
    meta_path = output_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved GAC bundle to {output_path.resolve()}")
    print(f"Train domains={train_domains} Train={meta['n_train']} Val={meta['n_val']}")


if __name__ == "__main__":
    main()
