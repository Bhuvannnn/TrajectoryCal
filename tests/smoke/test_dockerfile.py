"""Optional Docker image build smoke test.

Set ``RUN_DOCKER_SMOKE=1`` to run in CI or locally when Docker is available.
Documented in docs/SETUP_GUIDE.md — not required for default pytest runs.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DOCKERFILE = _REPO_ROOT / "docker" / "Dockerfile"


@pytest.mark.smoke
def test_dockerfile_builds() -> None:
    if os.environ.get("RUN_DOCKER_SMOKE") != "1":
        pytest.skip("Set RUN_DOCKER_SMOKE=1 to build the Docker image")

    if shutil.which("docker") is None:
        pytest.skip("docker CLI not installed")

    subprocess.run(
        [
            "docker",
            "build",
            "-f",
            str(_DOCKERFILE),
            "-t",
            "trajectorycal-api:smoke-test",
            str(_REPO_ROOT),
        ],
        check=True,
        timeout=600,
    )
