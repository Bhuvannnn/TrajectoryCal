"""GAC OOD transfer: train on A+B, score domain C without refit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from trajectorycal.calibration.dataset import (
    build_labeled_matrix,
    load_trajectories_from_domain_dirs,
)
from trajectorycal.features.synthetic import (
    GAC_OOD_DOMAIN,
    GAC_TRAIN_DOMAINS,
    write_gac_domain_datasets,
)
from trajectorycal.gac.bundle import GACBundle, is_gac_bundle
from trajectorycal.gac.train import train_gac_bundle


def test_gac_ood_scores_in_unit_interval(tmp_path: Path) -> None:
    base = tmp_path / "data"
    write_gac_domain_datasets(base, per_domain=30)

    train_traj = load_trajectories_from_domain_dirs(base, list(GAC_TRAIN_DOMAINS))
    train_matrix = build_labeled_matrix(train_traj)

    bundle = train_gac_bundle(
        train_matrix.X,
        train_matrix.y,
        train_matrix.X,
        train_matrix.y,
        feature_names=train_matrix.feature_names,
        train_domains=list(GAC_TRAIN_DOMAINS),
        use_isotonic=False,
    )
    model_path = tmp_path / "gac_calibrator.joblib"
    bundle.save(model_path)
    assert is_gac_bundle(model_path)

    loaded = GACBundle.load(model_path)
    ood_traj = load_trajectories_from_domain_dirs(base, [GAC_OOD_DOMAIN])
    ood_matrix = build_labeled_matrix(ood_traj)
    probs = loaded.predict_proba(ood_matrix.X)

    assert probs.shape == (len(ood_matrix.y),)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)

    report_path = tmp_path / "ood_metrics.json"
    from trajectorycal.calibration.metrics import compute_metrics

    metrics = compute_metrics(ood_matrix.y, probs)
    report_path.write_text(
        json.dumps({"ood_domain": GAC_OOD_DOMAIN, "metrics": metrics}, indent=2) + "\n",
        encoding="utf-8",
    )
    assert report_path.exists()
