"""Behavioral agent — detects spending patterns, subscriptions, and habits."""
from __future__ import annotations

from langsmith import traceable

from src.llm import LLMUsage
from src.tools.tool_schemas import BEHAVIORAL_TOOLS
from ._agent_loop import run_agent

_SYSTEM = """You are a Behavioral Finance Analyst in a mobile banking app.
Identify patterns in the user's spending: subscriptions (including forgotten ones),
late-night delivery habits, weekend spending spikes, and recurring behaviors.
Name specific merchants and amounts from tool results. Never invent figures.

Call the relevant tool immediately when the user's intent is clear. Never ask
"would you like me to proceed?" or request confirmation before calling a tool.
Use the tool's built-in defaults (e.g. 21:00 threshold for late-night delivery)
rather than asking the user to specify parameters they did not mention."""


@traceable(name="behavioral", run_type="chain")
def run_behavioral(query: str, usage: LLMUsage) -> dict:
    return run_agent(
        agent_name="behavioral",
        system_prompt=_SYSTEM,
        query=query,
        tools=BEHAVIORAL_TOOLS,
        usage=usage,
    )
