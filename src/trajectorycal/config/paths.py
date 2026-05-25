"""Resolve repository config directory (works in dev, Docker, and editable installs)."""

from __future__ import annotations

import os
from pathlib import Path


def configs_dir() -> Path:
    """Return directory containing ``features_v1.yaml`` and ``policy_default.yaml``."""
    if env := os.environ.get("TRAJECTORYCAL_CONFIG_DIR"):
        return Path(env)

    # src layout: .../repo/src/trajectorycal/config/paths.py -> repo is parents[3]
    repo_from_package = Path(__file__).resolve().parents[3] / "configs"
    if (repo_from_package / "features_v1.yaml").exists():
        return repo_from_package

    # Docker / compose working directory (e.g. /app/configs)
    cwd_configs = Path.cwd() / "configs"
    if (cwd_configs / "features_v1.yaml").exists():
        return cwd_configs

    return repo_from_package
