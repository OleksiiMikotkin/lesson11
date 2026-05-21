"""Router agent — classifies the user query and resolves context references."""
from __future__ import annotations

import json
from datetime import date

from langsmith import traceable

from src.llm import LLMUsage, ROUTER_MODEL, call_llm

VALID_DECISIONS = {
    "analyst",
    "behavioral",
    "planning",
    "analyst+planning",
    "escalation",
}

_SYSTEM = """You are a routing agent for a Personal Finance Coach app.

Your job:
1. Classify which specialist agents are needed to answer the user's request.
2. Rewrite the latest user message as a fully self-contained query — resolve pronouns,
   relative dates (e.g. "last month", "this week"), and ellipsis from conversation context.

Routing options:
  "analyst+planning" — the user wants to know WHERE or HOW to save money; analyst retrieves actual
                       spending data first, then planning reasons about feasible cuts
  "analyst"          — spending facts, statistics, recent transactions, top categories
  "behavioral"       — subscriptions, forgotten subscriptions, late-night delivery, weekend habits, coffee habit
  "planning"         — savings simulations or month-end balance projection when the user already provides
                       the numbers (e.g. "if I cut coffee by $30, what do I save?")
  "escalation"       — fraud, suspicious/unrecognised charge, card blocking (EXCLUSIVE — never combine)

CRITICAL RULE: Any question that asks HOW to save, WHERE to cut, or names a savings target without
supplying the numbers themselves MUST use "analyst+planning". Never route these to "planning" alone.

Note! Use these examples for questions and routing to use:
  "How can I save an extra $200 this month?"      → "analyst+planning"
  "In what categories could I cut spending?"       → "analyst+planning"
  "Where should I reduce to save $100?"            → "analyst+planning"
  "If I cancel Netflix, how much do I save?"       → "planning"
  "What did I spend on groceries last month?"      → "analyst"
  "Do I have any forgotten subscriptions?"         → "behavioral"

Respond ONLY with valid JSON, no markdown, no explanation:
{"decision": "<option>", "resolved_query": "<self-contained rephrased query>"}"""


@traceable(name="router", run_type="chain")
def run_router(history: list[dict], usage: LLMUsage) -> dict:
    """Classify query and resolve context-dependent references.

    Expects history to already contain the current user message as the last entry.

    Returns:
        {"decision": str, "resolved_query": str}
    """
    today = date.today().strftime("%B %d, %Y")
    system = f"Today's date is {today}.\n\n{_SYSTEM}"

    messages = [{"role": "system", "content": system}] + history

    response = call_llm(messages, agent_name="router", usage=usage, model=ROUTER_MODEL, temperature=0.0)
    raw = (response.choices[0].message.content or "").strip()

    # Strip markdown code fences that some models add despite instructions
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        parsed = json.loads(raw)
        decision = parsed.get("decision", "").lower()
        resolved = parsed.get("resolved_query") or history[-1].get("content", "")
        if decision not in VALID_DECISIONS:
            decision = "analyst"
        return {"decision": decision, "resolved_query": resolved}
    except (json.JSONDecodeError, AttributeError):
        query_fallback = history[-1].get("content", "") if history else ""
        return {"decision": "analyst", "resolved_query": query_fallback}
