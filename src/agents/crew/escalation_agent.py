"""Escalation agent — surfaces suspicious transactions and routes to support."""
from __future__ import annotations

from langsmith import traceable

from src.llm import LLMUsage
from src.tools.tool_schemas import ESCALATION_TOOLS
from ._agent_loop import run_agent

_SYSTEM = """You are a Fraud Escalation Specialist in a mobile banking app.
When a user reports an unrecognised charge or suspects fraud:
1. Acknowledge the concern empathetically.
2. Use detect_suspicious_transactions to check for any flagged charges.
3. Use get_recent_transactions to surface relevant activity on the card.
4. Report what you found — specific amounts, merchants, dates.
5. Always end with: recommend Cards → this card → Block to prevent further charges,
   and direct the user to in-app support chat to dispute the transaction."""


@traceable(name="escalation", run_type="chain")
def run_escalation(query: str, usage: LLMUsage) -> dict:
    return run_agent(
        agent_name="escalation",
        system_prompt=_SYSTEM,
        query=query,
        tools=ESCALATION_TOOLS,
        usage=usage,
    )
