#!/usr/bin/env python3
"""Launch TrajectoryCal interview showcase UI.

Usage:
    python demos/showcase/run.py
    # → http://127.0.0.1:8765
"""

from __future__ import annotations

import sys
import webbrowser
from pathlib import Path

import uvicorn

_REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))

    model = _REPO / "artifacts" / "gac_calibrator.joblib"
    if not model.exists():
        print("Model not found. Run once:")
        print("  python scripts/generate_synthetic.py --count 100")
        print("  python scripts/train_calibrator.py")
        return 1

    runs = Path(__file__).resolve().parent / "fixtures" / "runs.json"
    if not runs.exists():
        print("Building showcase fixtures...")
        from demos.showcase.build_runs import main as build

        build()

    url = "http://127.0.0.1:8765"
    print(f"TrajectoryCal showcase → {url}")
    print("Press Ctrl+C to stop.")
    webbrowser.open(url)
    uvicorn.run(
        "demos.showcase.app:app",
        host="127.0.0.1",
        port=8765,
        reload=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
