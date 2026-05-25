"""FastAPI integration: ingest events and score trajectory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from trajectorycal.api.app import create_app
from trajectorycal.api.deps import build_services
from trajectorycal.calibration.dataset import build_labeled_matrix, load_trajectories_from_dir
from trajectorycal.config.settings import Settings
from trajectorycal.features.synthetic import write_synthetic_dataset
from trajectorycal.gac.train import train_gac_bundle
from trajectorycal.schema.events import TrajectoryEvent


@pytest.fixture
def api_client(tmp_path: Path) -> TestClient:
    data_dir = tmp_path / "synthetic"
    write_synthetic_dataset(data_dir, count=30, seed_offset=7)
    trajectories = load_trajectories_from_dir(data_dir)
    matrix = build_labeled_matrix(trajectories)

    bundle = train_gac_bundle(
        matrix.X,
        matrix.y,
        matrix.X,
        matrix.y,
        feature_names=matrix.feature_names,
        train_domains=["synthetic"],
        use_isotonic=False,
    )
    model_path = tmp_path / "gac_calibrator.joblib"
    bundle.save(model_path)

    settings = Settings(
        sqlite_path=tmp_path / "test.db",
        model_path=model_path,
    )
    services = build_services(settings)
    app = create_app(services=services)
    return TestClient(app)


def test_health(api_client: TestClient) -> None:
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


FIXTURE_EVENTS = (
    Path(__file__).resolve().parents[1] / "fixtures" / "events" / "minimal_trace.json"
)


def test_ingest_and_score_flow(api_client: TestClient) -> None:
    fixture_path = FIXTURE_EVENTS
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    trace_id = payload["trace_id"]
    events = [TrajectoryEvent.model_validate(raw) for raw in payload["events"]]

    for event in events:
        response = api_client.post("/v1/events", json=event.model_dump(mode="json"))
        assert response.status_code == 201, response.text

    get_response = api_client.get(f"/v1/trajectories/{trace_id}")
    assert get_response.status_code == 200
    assert get_response.json()["trace_id"] == trace_id
    assert len(get_response.json()["events"]) == len(events)

    score_response = api_client.post(f"/v1/score/{trace_id}")
    assert score_response.status_code == 200
    result = score_response.json()
    assert result["trace_id"] == trace_id
    assert 0.0 <= result["p_success"] <= 1.0
    assert result["policy_action"] in {
        "continue",
        "request_data",
        "run_verifier",
        "escalate_human",
        "stop",
    }
    assert isinstance(result["policy_reason"], str)
    assert isinstance(result["top_contributions"], list)


def test_batch_ingest(api_client: TestClient) -> None:
    payload = json.loads(FIXTURE_EVENTS.read_text(encoding="utf-8"))
    events = [
        TrajectoryEvent.model_validate(raw).model_dump(mode="json")
        for raw in payload["events"]
    ]

    response = api_client.post("/v1/events/batch", json={"events": events})
    assert response.status_code == 201
    assert response.json()["ingested"] == len(events)


def test_score_unknown_trace_returns_404(api_client: TestClient) -> None:
    response = api_client.post("/v1/score/unknown-trace-id")
    assert response.status_code == 404
