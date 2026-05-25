"""Three-node LangGraph demo: plan → tool → answer.

See docs/PROMPTS.md Phase 6.
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from trajectorycal.adapters.langgraph import LangGraphTrajectoryAdapter

from .mock_llm import MockLLM
from .tools import math_eval, search_mock

TaskKind = Literal["math", "search"]


class AgentState(TypedDict):
    task: str
    task_kind: TaskKind
    failure_mode: bool
    plan: str
    tool_name: str
    tool_output: str
    tool_success: bool
    answer: str


def build_demo_graph(
    adapter: LangGraphTrajectoryAdapter,
    llm: MockLLM,
) -> Any:
    """Compile plan → tool → answer graph with trajectory emissions."""

    def plan_node(state: AgentState) -> dict[str, str]:
        response = llm.invoke(node="plan", task=state["task"])
        adapter.emit_system("langgraph demo run started")
        adapter.emit_plan_update(response.content)
        adapter.emit_llm_call(
            model_id="mock-llm",
            confidence=response.confidence,
            content=response.content,
        )
        tool_name = "math_eval" if state["task_kind"] == "math" else "search_mock"
        return {"plan": response.content, "tool_name": tool_name}

    def tool_node(state: AgentState) -> dict[str, object]:
        tool_name = state["tool_name"]
        adapter.emit_tool_call(tool_name, arguments={"task": state["task"]})

        if state["failure_mode"]:
            success, output = False, "intentional failure for demo"
        elif tool_name == "math_eval":
            success, output = math_eval(state["task"])
        else:
            success, output = search_mock(state["task"])

        adapter.emit_tool_result(tool_name, success=success, output=output)
        return {"tool_output": output, "tool_success": success}

    def answer_node(state: AgentState) -> dict[str, str]:
        context = f"tool_success={state['tool_success']}; output={state['tool_output']}"
        response = llm.invoke(node="answer", task=state["task"], context=context)
        adapter.emit_llm_call(
            model_id="mock-llm",
            confidence=response.confidence,
            content=response.content,
        )
        return {"answer": response.content}

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("tool", tool_node)
    graph.add_node("answer", answer_node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "tool")
    graph.add_edge("tool", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


def run_demo_agent(
    *,
    task: str,
    task_kind: TaskKind = "math",
    failure_mode: bool = False,
    adapter: LangGraphTrajectoryAdapter,
    llm: MockLLM | None = None,
) -> AgentState:
    """Execute the demo graph and return final state."""
    graph = build_demo_graph(adapter, llm or MockLLM())
    initial: AgentState = {
        "task": task,
        "task_kind": task_kind,
        "failure_mode": failure_mode,
        "plan": "",
        "tool_name": "",
        "tool_output": "",
        "tool_success": True,
        "answer": "",
    }
    return graph.invoke(initial)
