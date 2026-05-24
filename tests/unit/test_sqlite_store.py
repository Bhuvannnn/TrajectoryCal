"""SQLite trajectory store tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trajectorycal.config.settings import Settings
from trajectorycal.errors import StoreError
from trajectorycal.schema.events import Trajectory, TrajectoryEvent
from trajectorycal.store.factory import create_store
from trajectorycal.store.sqlite import SQLiteTrajectoryStore

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "events" / "minimal_trace.json"


@pytest.fixture
def store(tmp_path: Path) -> SQLiteTrajectoryStore:
    return SQLiteTrajectoryStore(tmp_path / "test.db")


def _load_fixture() -> Trajectory:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    events = [TrajectoryEvent.model_validate(e) for e in raw["events"]]
    return Trajectory(
        trace_id=raw["trace_id"],
        events=events,
        label_success=raw.get("label_success"),
        domain=raw.get("domain", "default"),
    )


def test_roundtrip_minimal_trace(store: SQLiteTrajectoryStore) -> None:
    trajectory = _load_fixture()
    assert len(trajectory.events) == 10
    for event in trajectory.events:
        store.append_event(event)
    loaded = store.get_trajectory(trajectory.trace_id)
    assert loaded is not None
    assert loaded.model_dump() == trajectory.model_dump()


def test_list_runs(store: SQLiteTrajectoryStore) -> None:
    trajectory = _load_fixture()
    for event in trajectory.events:
        store.append_event(event)
    runs = store.list_runs(limit=10)
    assert len(runs) == 1
    assert runs[0].trace_id == trajectory.trace_id
    assert runs[0].event_count == 10
    assert runs[0].label_success is True
    assert runs[0].domain == "synthetic"


def test_duplicate_step_rejected(store: SQLiteTrajectoryStore) -> None:
    event = TrajectoryEvent.model_validate(
        {
            "trace_id": "dup",
            "run_id": "r1",
            "step_index": 0,
            "timestamp": "2026-05-24T12:00:00+00:00",
            "event_type": "system",
            "payload": {"message": "one"},
        }
    )
    store.append_event(event)
    with pytest.raises(StoreError):
        store.append_event(event)


def test_get_unknown_trace(store: SQLiteTrajectoryStore) -> None:
    assert store.get_trajectory("missing") is None


def test_create_store_from_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "settings.db"
    monkeypatch.setenv("TRAJECTORYCAL_SQLITE_PATH", str(db))
    settings = Settings()
    store = create_store(settings)
    assert isinstance(store, SQLiteTrajectoryStore)
