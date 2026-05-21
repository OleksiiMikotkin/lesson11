"""
LangGraph multi-agent crew for Personal Finance Coach.

Patterns:
  Routing      — router classifies query, conditional edges activate only the needed agent
  Orchestrator — synthesizer wraps the specialist finding into the final answer

Graph:
    START → router ─┬──► analyst    ─┐
                    ├──► behavioral ─┼──► synthesizer → END
                    ├──► planning   ─┘ ↑
                    ├──► analyst+planning fans out to analyst AND planning ─┘
                    └──► escalation ──────────────────────────────────────► END  (bypass synthesizer)
"""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from langsmith import traceable, get_current_run_tree

from src.llm import LLMUsage
from .analyst_agent import run_analyst
from .behavioral_agent import run_behavioral
from .escalation_agent import run_escalation
from .planning_agent import run_planning
from .router_agent import run_router
from .synthesizer_agent import run_synthesizer


class FinanceCrewState(TypedDict, total=False):
    query: str
    history: list[dict]
    resolved_query: str
    route_decision: str
    analyst_result: dict | None
    behavioral_result: dict | None
    planning_result: dict | None
    escalation_result: dict | None
    usage: LLMUsage
    final_answer: str


# ── Node functions ────────────────────────────────────────────────────────────

def router_node(state: FinanceCrewState) -> dict:
    result = run_router(state["history"], state["usage"])
    return {"route_decision": result["decision"], "resolved_query": result["resolved_query"]}


def route_after_router(state: FinanceCrewState) -> list[str]:
    routes = {
        "analyst":          ["analyst"],
        "behavioral":       ["behavioral"],
        "planning":         ["planning"],
        "analyst+planning": ["analyst", "planning"],
        "escalation":       ["escalation"],
    }
    return routes.get(state.get("route_decision", "analyst"), ["analyst"])


def analyst_node(state: FinanceCrewState) -> dict:
    return {"analyst_result": run_analyst(state["resolved_query"], state["usage"])}


def behavioral_node(state: FinanceCrewState) -> dict:
    return {"behavioral_result": run_behavioral(state["resolved_query"], state["usage"])}


def planning_node(state: FinanceCrewState) -> dict:
    return {"planning_result": run_planning(state["resolved_query"], state["usage"])}


def escalation_node(state: FinanceCrewState) -> dict:
    result = run_escalation(state["resolved_query"], state["usage"])
    # Escalation bypasses the synthesizer — write final_answer directly
    return {"escalation_result": result, "final_answer": result.get("answer", "")}


def synthesizer_node(state: FinanceCrewState) -> dict:
    answer = run_synthesizer(
        resolved_query=state["resolved_query"],
        analyst_result=state.get("analyst_result"),
        behavioral_result=state.get("behavioral_result"),
        planning_result=state.get("planning_result"),
        escalation_result=state.get("escalation_result"),
        usage=state["usage"],
    )
    return {"final_answer": answer}


# ── Graph assembly ────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(FinanceCrewState)

    g.add_node("router",      router_node)
    g.add_node("analyst",     analyst_node)
    g.add_node("behavioral",  behavioral_node)
    g.add_node("planning",    planning_node)
    g.add_node("escalation",  escalation_node)
    g.add_node("synthesizer", synthesizer_node)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router",
        route_after_router,
        {"analyst": "analyst", "behavioral": "behavioral", "planning": "planning", "escalation": "escalation"},
    )
    # Fan-in: LangGraph waits only for agents that were actually started
    g.add_edge("analyst",    "synthesizer")
    g.add_edge("behavioral", "synthesizer")
    g.add_edge("planning",   "synthesizer")
    g.add_edge("synthesizer", END)
    # Escalation bypasses synthesizer — it produces a complete response itself
    g.add_edge("escalation", END)

    return g.compile()


# ── Public API ────────────────────────────────────────────────────────────────

@traceable(name="crew", run_type="chain", metadata={"architecture": "crew"})
def run_crew(query: str, history: list[dict]) -> dict:
    """Run one user turn through the multi-agent crew.

    Args:
        query:   The user's message for this turn.
        history: Mutable list of past messages (user / assistant roles).
                 Appended in-place — caller's reference stays current.

    Returns:
        {
            "architecture":   "crew",
            "answer":         str,
            "route_decision": str,
            "tool_calls":     list[dict],   # all tools from all agents
            "agent_results":  dict,         # per-agent text findings
            "usage":          LLMUsage,
        }
    """
    usage = LLMUsage()
    history.append({"role": "user", "content": query})

    app = build_graph()
    final_state = app.invoke({
        "query":   query,
        "history": history,   # router reads this; last entry is the current query
        "usage":   usage,
    })

    answer = final_state.get("final_answer", "")
    history.append({"role": "assistant", "content": answer})

    # Aggregate tool calls and per-agent answers
    all_tool_calls: list[dict] = []
    agent_results: dict[str, str] = {}
    agent_tool_calls: dict[str, list[str]] = {}
    for key in ("analyst_result", "behavioral_result", "planning_result", "escalation_result"):
        result = final_state.get(key)
        if result:
            agent_name = key.replace("_result", "")
            agent_results[agent_name] = result.get("answer", "")
            tools = result.get("tool_calls", [])
            agent_tool_calls[agent_name] = [tc["tool"] for tc in tools]
            all_tool_calls.extend(tools)

    # ── Per-agent cost breakdown and inter-agent overhead ────────────────────
    total_tokens = usage.input_tokens + usage.output_tokens
    _orchestration = {"router", "synthesizer"}
    overhead_tokens = sum(
        v["input_tokens"] + v["output_tokens"]
        for k, v in usage.by_agent.items()
        if k in _orchestration
    )
    inter_agent_overhead_pct = round(overhead_tokens / total_tokens * 100, 1) if total_tokens else 0.0
    cost_breakdown_by_agent = {k: round(v["cost_usd"], 6) for k, v in usage.by_agent.items()}

    rt = get_current_run_tree()
    if rt is not None:
        if rt.extra is None:
            rt.extra = {}
        rt.extra.setdefault("metadata", {}).update({
            "inter_agent_overhead_pct": inter_agent_overhead_pct,
            "cost_breakdown_by_agent":  cost_breakdown_by_agent,
        })
        rt.patch()

    return {
        "architecture":              "crew",
        "answer":                    answer,
        "route_decision":            final_state.get("route_decision", "unknown"),
        "tool_calls":                all_tool_calls,
        "agent_results":             agent_results,
        "agent_tool_calls":          agent_tool_calls,
        "usage":                     usage,
        "inter_agent_overhead_pct":  inter_agent_overhead_pct,
        "cost_breakdown_by_agent":   cost_breakdown_by_agent,
    }


def graph_mermaid() -> str:
    return build_graph().get_graph().draw_mermaid()
