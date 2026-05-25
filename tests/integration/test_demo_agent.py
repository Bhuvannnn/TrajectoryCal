"""LangGraph demo agent end-to-end against in-process API (mock LLM)."""

from __future__ import annotations

from pathlib import Path

import pytest
from demos.langgraph_agent.agent import run_demo_agent
from demos.langgraph_agent.mock_llm import MockLLM
from fastapi.testclient import TestClient

from trajectorycal.adapters.collector import HttpApiEventCollector
from trajectorycal.adapters.langgraph import LangGraphTrajectoryAdapter
from trajectorycal.api.app import create_app
from trajectorycal.api.deps import build_services
from trajectorycal.calibration.dataset import build_labeled_matrix, load_trajectories_from_dir
from trajectorycal.config.settings import Settings
from trajectorycal.features.synthetic import write_synthetic_dataset
from trajectorycal.gac.train import train_gac_bundle

pytest.importorskip("langgraph")


@pytest.fixture
def demo_api_client(tmp_path: Path) -> TestClient:
    data_dir = tmp_path / "synthetic"
    write_synthetic_dataset(data_dir, count=20, seed_offset=3)
    matrix = build_labeled_matrix(load_trajectories_from_dir(data_dir))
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
    settings = Settings(sqlite_path=tmp_path / "demo.db", model_path=model_path)
    return TestClient(create_app(services=build_services(settings)))


def test_demo_agent_ingests_scores_and_lists_trajectory(demo_api_client: TestClient) -> None:
    trace_id = "trace-demo-integration"
    collector = HttpApiEventCollector(demo_api_client)
    adapter = LangGraphTrajectoryAdapter(trace_id=trace_id, collector=collector, domain="demo")

    state = run_demo_agent(
        task="15 + 27",
        task_kind="math",
        failure_mode=False,
        adapter=adapter,
        llm=MockLLM(),
    )
    assert state["tool_success"] is True
    assert "42" in state["tool_output"]

    get_resp = demo_api_client.get(f"/v1/trajectories/{trace_id}")
    assert get_resp.status_code == 200
    events = get_resp.json()["events"]
    assert len(events) >= 5

    score_resp = demo_api_client.post(f"/v1/score/{trace_id}", json={})
    assert score_resp.status_code == 200
    result = score_resp.json()
    assert result["trace_id"] == trace_id
    assert 0.0 <= result["p_success"] <= 1.0
    assert result["policy_action"] in {
        "continue",
        "request_data",
        "run_verifier",
        "escalate_human",
        "stop",
    }


def test_demo_agent_failure_mode_tool_error(demo_api_client: TestClient) -> None:
    trace_id = "trace-demo-failure"
    collector = HttpApiEventCollector(demo_api_client)
    adapter = LangGraphTrajectoryAdapter(trace_id=trace_id, collector=collector)

    state = run_demo_agent(
        task="broken",
        task_kind="search",
        failure_mode=True,
        adapter=adapter,
        llm=MockLLM(),
    )
    assert state["tool_success"] is False

    score_resp = demo_api_client.post(f"/v1/score/{trace_id}", json={})
    assert score_resp.status_code == 200
