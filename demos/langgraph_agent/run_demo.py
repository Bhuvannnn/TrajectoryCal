#!/usr/bin/env python3
"""Run LangGraph demo agent and stream events to TrajectoryCal API.

Usage:
    python demos/langgraph_agent/run_demo.py --mock
    python demos/langgraph_agent/run_demo.py --task "2+2" --task-kind math
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from uuid import uuid4

import httpx

from trajectorycal.adapters.collector import HttpApiEventCollector
from trajectorycal.adapters.langgraph import LangGraphTrajectoryAdapter
from trajectorycal.config.settings import Settings

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_llm(settings: Settings, *, force_mock: bool) -> "MockLLM":
    from demos.langgraph_agent.mock_llm import MockLLM

    if force_mock or settings.llm_mode == "mock":
        return MockLLM()

    if settings.llm_mode == "groq":
        from langchain_openai import ChatOpenAI

        ChatOpenAI(
            base_url="https://api.groq.com/openai/v1",
            model="llama-3.1-8b-instant",
        )
        logger.warning("groq mode configured; demo uses MockLLM for deterministic events")
        return MockLLM()

    if settings.llm_mode == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        ChatGoogleGenerativeAI(model="gemini-2.0-flash")
        logger.warning("google mode configured; demo uses MockLLM for deterministic events")
        return MockLLM()

    return MockLLM()


def main() -> int:
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

    from demos.langgraph_agent.agent import run_demo_agent
    from demos.langgraph_agent.mock_llm import MockLLM

    parser = argparse.ArgumentParser(description="TrajectoryCal LangGraph demo")
    parser.add_argument("--mock", action="store_true", help="Force mock LLM (default in CI)")
    parser.add_argument("--task", default="12 + 8", help="Task passed to tools/LLM")
    parser.add_argument(
        "--task-kind",
        choices=["math", "search"],
        default="math",
        help="Tool selection: math_eval or search_mock",
    )
    parser.add_argument(
        "--failure-mode",
        action="store_true",
        help="Force tool failure for policy/verifier demos",
    )
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000",
        help="TrajectoryCal API base URL",
    )
    parser.add_argument(
        "--trace-id",
        default=None,
        help="Fixed trace_id (default: unique id per run to avoid 409 on re-run)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    settings = Settings()

    trace_id = args.trace_id or f"trace-demo-{args.task_kind}-{uuid4().hex[:8]}"
    logger.info("using trace_id=%s", trace_id)
    with httpx.Client(base_url=args.api_url, timeout=30.0) as client:
        collector = HttpApiEventCollector(client, base_url=args.api_url)
        adapter = LangGraphTrajectoryAdapter(
            trace_id=trace_id,
            collector=collector,
            domain="demo",
        )
        llm = _build_llm(settings, force_mock=args.mock)
        state = run_demo_agent(
            task=args.task,
            task_kind=args.task_kind,
            failure_mode=args.failure_mode,
            adapter=adapter,
            llm=llm,
        )

        score_resp = client.post(f"/v1/score/{trace_id}", json={})
        score_resp.raise_for_status()
        result = score_resp.json()

    print(json.dumps({"state": state, "calibration": result}, indent=2))
    logger.info(
        "demo_complete",
        extra={
            "trace_id": trace_id,
            "p_success": result.get("p_success"),
            "policy_action": result.get("policy_action"),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
