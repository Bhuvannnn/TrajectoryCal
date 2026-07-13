#!/usr/bin/env python3
"""Build static showcase runs JSON from curated interview scenarios."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from trajectorycal.schema.events import Trajectory, TrajectoryEvent

_ROOT = Path(__file__).resolve().parent
_FIXTURES = _ROOT / "fixtures"
_MINIMAL = Path(__file__).resolve().parents[2] / "tests/fixtures/events/minimal_trace.json"


def _load_minimal_events() -> list[TrajectoryEvent]:
    trajectory = Trajectory.model_validate(json.loads(_MINIMAL.read_text(encoding="utf-8")))
    return list(trajectory.events)


def _reindex(trace_id: str, events: list[TrajectoryEvent]) -> list[TrajectoryEvent]:
    ordered = sorted(events, key=lambda event: (event.timestamp, event.step_index))
    return [
        event.model_copy(update={"trace_id": trace_id, "step_index": index})
        for index, event in enumerate(ordered)
    ]


def _trajectory(trace_id: str, events: list[TrajectoryEvent], *, label_success: bool) -> Trajectory:
    return Trajectory(
        trace_id=trace_id,
        events=_reindex(trace_id, events),
        label_success=label_success,
        domain="showcase",
    )


def build_clean_success() -> Trajectory:
    return Trajectory.model_validate(json.loads(_MINIMAL.read_text(encoding="utf-8")))


def build_tool_failure() -> Trajectory:
    """One failed tool among several — partial error rate, not a hard zero."""
    events: list[TrajectoryEvent] = []
    extras: list[TrajectoryEvent] = []
    for name in ("run_lint", "run_format"):
        extras.append(
            TrajectoryEvent(
                trace_id="showcase-tool-failure",
                run_id="run-001",
                step_index=99,
                timestamp=datetime(2026, 5, 24, 12, 0, 4, tzinfo=UTC),
                event_type="tool_call",
                framework="showcase",
                payload={"tool_name": name},
                metadata={},
            )
        )
        extras.append(
            TrajectoryEvent(
                trace_id="showcase-tool-failure",
                run_id="run-001",
                step_index=99,
                timestamp=datetime(2026, 5, 24, 12, 0, 5, tzinfo=UTC),
                event_type="tool_result",
                framework="showcase",
                payload={"tool_name": name, "success": True},
                metadata={},
            )
        )

    for event in _load_minimal_events():
        if event.event_type == "tool_result" and event.payload.get("tool_name") == "search":
            payload = dict(event.payload)
            payload["success"] = False
            events.append(event.model_copy(update={"payload": payload}))
            events.extend(extras)
        else:
            events.append(event)

    return _trajectory("showcase-tool-failure", events, label_success=False)


def build_plan_churn() -> Trajectory:
    """Repeated plan revisions plus falling confidence."""
    events: list[TrajectoryEvent] = []
    for event in _load_minimal_events():
        events.append(event)
        if event.event_type == "plan_update" and event.step_index == 2:
            for text in ("Revise: try alternate fix", "Revise: rollback and retry"):
                events.append(
                    TrajectoryEvent(
                        trace_id="showcase-plan-churn",
                        run_id="run-001",
                        step_index=99,
                        timestamp=datetime(2026, 5, 24, 12, 0, 2, 30, tzinfo=UTC),
                        event_type="plan_update",
                        framework="showcase",
                        payload={"plan_text": text},
                        metadata={},
                    )
                )
        if event.event_type == "llm_call" and event.step_index == 6:
            payload = dict(event.payload)
            payload["confidence"] = 0.50
            events[-1] = event.model_copy(update={"payload": payload})

    return _trajectory("showcase-plan-churn", events, label_success=False)


def build_low_confidence() -> Trajectory:
    """Tools succeed but confidence collapses on the final LLM step."""
    events: list[TrajectoryEvent] = []
    for event in _load_minimal_events():
        if event.event_type == "llm_call" and event.step_index == 6:
            payload = dict(event.payload)
            payload["confidence"] = 0.44
            events.append(event.model_copy(update={"payload": payload}))
        else:
            events.append(event)
    return _trajectory("showcase-low-confidence", events, label_success=False)


def _run(
    run_id: str,
    *,
    title: str,
    subtitle: str,
    task: str,
    trajectory: Trajectory,
) -> dict[str, object]:
    return {
        "id": run_id,
        "title": title,
        "subtitle": subtitle,
        "task": task,
        "trajectory": trajectory.model_dump(mode="json"),
    }


def main() -> None:
    runs: list[dict[str, object]] = [
        _run(
            "clean-success",
            title="Clean agent run",
            subtitle="Tools succeed · stable plan · P(success) ~83%",
            task="Research topic → search → summarize",
            trajectory=build_clean_success(),
        ),
        _run(
            "tool-failure",
            title="Tool failure run",
            subtitle="One tool fails among several · P(success) ~12%",
            task="Fix login bug → read_file ok → run_tests FAILED → lint ok",
            trajectory=build_tool_failure(),
        ),
        _run(
            "plan-churn",
            title="Plan churn run",
            subtitle="Strategy keeps changing · confidence drops · P(success) ~30%",
            task="Patch auth.py → plan revised twice → uncertain finish",
            trajectory=build_plan_churn(),
        ),
        _run(
            "low-confidence",
            title="Low confidence run",
            subtitle="Process wobbles on final step · P(success) ~15%",
            task="All tools succeed but final LLM confidence falls to 0.44",
            trajectory=build_low_confidence(),
        ),
    ]
    _FIXTURES.mkdir(parents=True, exist_ok=True)
    out = _FIXTURES / "runs.json"
    out.write_text(json.dumps({"runs": runs}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(runs)} runs to {out}")


if __name__ == "__main__":
    main()
