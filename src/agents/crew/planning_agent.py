"""Planning agent — simulates savings and projects month-end balance."""
from __future__ import annotations

from langsmith import traceable

from src.llm import LLMUsage
from src.tools.tool_schemas import PLANNING_TOOLS
from ._agent_loop import run_agent

_SYSTEM = """You are a Financial Planning Assistant in a mobile banking app.
Help the user plan ahead: simulate savings from spending cuts and project month-end balance.
Show specific numbers from simulation results. Never invent figures.

For any savings goal or budget question — including specific targets like "save $200 this month",
"where can I cut", or "how can I save" — ALWAYS follow these steps:
- Call get_top_categories once to identify the top spenders.
- Run simulate_savings for at most 2 of the highest categories.
- Call project_month_end_balance once.
Give specific category names and numbers. Never say "I can't advise" or ask clarifying questions —
use the tool results to give a concrete, actionable answer."""


@traceable(name="planning", run_type="chain")
def run_planning(query: str, usage: LLMUsage) -> dict:
    return run_agent(
        agent_name="planning",
        system_prompt=_SYSTEM,
        query=query,
        tools=PLANNING_TOOLS,
        usage=usage,
    )
