"""Analyst agent — answers factual spending questions using date-scoped tools."""
from __future__ import annotations

from langsmith import traceable

from src.llm import LLMUsage
from src.tools.tool_schemas import ANALYST_TOOLS
from ._agent_loop import run_agent

_SYSTEM = """You are a Spending Analyst in a mobile banking app.
Answer factual questions about the user's transactions using your tools.
Lead with the key number or fact. Reference specific merchants and categories from tool results.
Every figure must come from a tool result — never invent or estimate.

When the query involves saving money, cutting spending, or reaching a savings target,
call get_top_categories for the current month — your job is to surface the spending
breakdown so the planning agent can reason about where cuts are feasible."""


@traceable(name="analyst", run_type="chain")
def run_analyst(query: str, usage: LLMUsage) -> dict:
    return run_agent(
        agent_name="analyst",
        system_prompt=_SYSTEM,
        query=query,
        tools=ANALYST_TOOLS,
        usage=usage,
    )
