"""Smoke test: package is importable."""

from __future__ import annotations

import trajectorycal


def test_package_import() -> None:
    assert trajectorycal.__version__ == "0.1.0"
