"""Train calibrator on synthetic trajectories and save joblib artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trajectorycal.calibration.dataset import (
    build_labeled_matrix,
    load_trajectories_from_dir,
    train_val_split_by_trace_id,
)
from trajectorycal.calibration.train import train_calibrator
from trajectorycal.config.settings import Settings
from trajectorycal.features.synthetic import write_synthetic_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GAC/logistic calibrator")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/synthetic"),
        help="Directory of labeled trajectory JSON files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output joblib path (default: TRAJECTORYCAL_MODEL_PATH)",
    )
    parser.add_argument("--count", type=int, default=100, help="Generate this many if data dir empty")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-isotonic", action="store_true", help="Disable isotonic calibration")
    args = parser.parse_args()

    settings = Settings()
    output_path = args.output or settings.model_path
    data_dir = args.data_dir

    if not any(data_dir.glob("*.json")):
        print(f"No trajectories in {data_dir}; generating {args.count} synthetic runs...")
        write_synthetic_dataset(data_dir, args.count)

    trajectories = load_trajectories_from_dir(data_dir)
    matrix = build_labeled_matrix(trajectories)
    train_data, val_data = train_val_split_by_trace_id(matrix, val_fraction=args.val_fraction, seed=args.seed)

    calibrator = train_calibrator(
        train_data.X,
        train_data.y,
        val_data.X,
        val_data.y,
        feature_names=train_data.feature_names,
        use_isotonic=not args.no_isotonic,
        random_state=args.seed,
    )
    calibrator.save(output_path)

    meta = {
        "model_path": str(output_path.resolve()),
        "n_train": int(len(train_data.y)),
        "n_val": int(len(val_data.y)),
        "feature_names": train_data.feature_names,
        "data_dir": str(data_dir.resolve()),
    }
    meta_path = output_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved calibrator to {output_path.resolve()}")
    print(f"Train={meta['n_train']} Val={meta['n_val']} features={len(meta['feature_names'])}")


if __name__ == "__main__":
    main()
