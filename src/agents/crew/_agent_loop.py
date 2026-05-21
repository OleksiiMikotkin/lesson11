"""Shared tool-use loop and tool registry used by all specialist agents."""
from __future__ import annotations

import json
from datetime import date

from src.llm import LLMUsage, call_llm
from src.llm import LLMUsage, ROUTER_MODEL
from src.tools.finance_tool import FinanceTools

_finance = FinanceTools()

TOOL_REGISTRY: dict[str, object] = {
    "get_top_categories":             _finance.get_top_categories,
    "get_transactions_in_period":     _finance.get_transactions_in_period,
    "get_spending_by_category":       _finance.get_spending_by_category,
    "get_spending_by_merchant":       _finance.get_spending_by_merchant,
    "get_recent_transactions":        _finance.get_recent_transactions,
    "detect_subscriptions":           _finance.detect_subscriptions,
    "detect_forgotten_subscriptions": _finance.detect_forgotten_subscriptions,
    "analyze_late_night_delivery":    _finance.analyze_late_night_delivery,
    "analyze_weekend_spending":       _finance.analyze_weekend_spending,
    "analyze_coffee_habit":           _finance.analyze_coffee_habit,
    "simulate_savings":               _finance.simulate_savings,
    "project_month_end_balance":      _finance.project_month_end_balance,
    "detect_suspicious_transactions": _finance.detect_suspicious_transactions,
}

_MAX_ITERATIONS = 5


def run_agent(
    *,
    agent_name: str,
    system_prompt: str,
    query: str,
    tools: list[dict],
    usage: LLMUsage,
) -> dict:
    """Run a specialist agent's tool-use loop for a single query.

    Returns:
        {"agent": str, "answer": str, "tool_calls": list[dict]}
    """
    today = date.today().strftime("%B %d, %Y")
    full_system = (
        f"Today's date is {today}. "
        f"The transaction dataset covers {_finance.dataset_date_range}. "
        f"Use this range as default when no dates are specified. "
        f"Do NOT reason about whether data exists for a given date — call the tool and let the result speak.\n\n{system_prompt}"
    )
    messages: list[dict] = [
        {"role": "system", "content": full_system},
        {"role": "user", "content": query},
    ]
    # print(f"\n[DEBUG] agent={agent_name} query={query!r}")
    # print(f"[DEBUG] system={full_system[:120]!r}")

    tool_calls_log: list[dict] = []
    iterations = 0

    for _ in range(_MAX_ITERATIONS):
        iterations += 1
        response = call_llm(
            messages,
            agent_name=agent_name,
            usage=usage,
            model=ROUTER_MODEL,
            tools=tools,
            temperature=0.1,
            tool_choice="required" if iterations == 1 else "auto",
        )
        msg = response.choices[0].message
        # print(f"[DEBUG] agent={agent_name} tool_calls={[tc.function.name for tc in msg.tool_calls] if msg.tool_calls else None}")

        if msg.tool_calls:
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            })
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                fn = TOOL_REGISTRY.get(tc.function.name)
                try:
                    result = fn(**args)
                except Exception as e:
                    result = {"error": str(e)}

                tool_calls_log.append({"tool": tc.function.name, "args": args, "result": result})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.function.name,
                    "content": json.dumps(result, ensure_ascii=False),
                })
            continue

        return {
            "agent":      agent_name,
            "answer":     msg.content or "",
            "tool_calls": tool_calls_log,
            "complete":   iterations <= 2,
        }

    return {"agent": agent_name, "answer": "[max iterations reached]", "tool_calls": tool_calls_log, "complete": False}
