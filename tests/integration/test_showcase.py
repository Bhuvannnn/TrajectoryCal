"""Integration tests for interview showcase UI."""

from __future__ import annotations

from pathlib import Path

import pytest
from demos.showcase.app import create_showcase_app
from fastapi.testclient import TestClient

_REPO = Path(__file__).resolve().parents[2]
_MODEL = _REPO / "artifacts" / "gac_calibrator.joblib"


@pytest.fixture
def showcase_client() -> TestClient:
    if not _MODEL.exists():
        pytest.skip("trained model required; run scripts/train_calibrator.py")
    return TestClient(create_showcase_app())


def test_showcase_lists_runs(showcase_client: TestClient) -> None:
    response = showcase_client.get("/api/runs")
    assert response.status_code == 200
    runs = response.json()
    assert len(runs) >= 4
    assert runs[0]["id"]


def test_showcase_scores_clean_success(showcase_client: TestClient) -> None:
    response = showcase_client.post("/api/runs/clean-success/score")
    assert response.status_code == 200
    body = response.json()
    assert "calibration" in body
    assert 0.0 <= body["calibration"]["p_success"] <= 1.0
    assert body["calibration"]["policy_action"]


def test_showcase_index_html(showcase_client: TestClient) -> None:
    response = showcase_client.get("/")
    assert response.status_code == 200
    assert "TrajectoryCal" in response.text
