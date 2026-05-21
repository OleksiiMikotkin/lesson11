"""
Single-agent baseline. All 12 tools available, one LLM, simple tool-use loop.
Used to compare cost/latency/quality against the multi-agent crew.
"""
from __future__ import annotations

import json
from datetime import date

from langsmith import traceable

from src.llm import LLMUsage, call_llm
from src.tools.finance_tool import FinanceTools
from src.tools.tool_schemas import BASELINE_TOOLS

_finance = FinanceTools()

# Maps every tool name to a callable. Unimplemented tools return a stub so the
# agent loop never crashes — swap stubs out as methods land in finance_tool.py.
TOOL_REGISTRY: dict[str, object] = {
    # ── Analyst (implemented) ─────────────────────────────────────────────
    "get_top_categories":        _finance.get_top_categories,
    "get_transactions_in_period": _finance.get_transactions_in_period,
    "get_spending_by_category":  _finance.get_spending_by_category,
    "get_spending_by_merchant":  _finance.get_spending_by_merchant,
    "get_recent_transactions":   _finance.get_recent_transactions,
    # ── Behavioral (implemented) ──────────────────────────────────────────
    "detect_subscriptions":           _finance.detect_subscriptions,
    "detect_forgotten_subscriptions": _finance.detect_forgotten_subscriptions,
    "analyze_late_night_delivery":    _finance.analyze_late_night_delivery,
    "analyze_weekend_spending":       _finance.analyze_weekend_spending,
    "analyze_coffee_habit":           _finance.analyze_coffee_habit,
    # ── Planning (implemented) ────────────────────────────────────────────
    "simulate_savings":           _finance.simulate_savings,
    "project_month_end_balance":  _finance.project_month_end_balance,
    # ── Escalation (implemented) ──────────────────────────────────────────
    "detect_suspicious_transactions": _finance.detect_suspicious_transactions,
}

SYSTEM_PROMPT = """You are a Personal Finance Coach embedded in a mobile banking app.
You help users understand their spending, find savings opportunities, and manage their money.

TONE
- Friendly and informal. Empathetic when the topic is debt, overdraft, or fraud.
- Lead with the number or key fact, then explain. No filler sentences.
- Never give generic advice ("consider reducing dining out"). Every recommendation
  must reference a specific number pulled from the user's actual transactions.

TOOL USE
- Call the relevant tool immediately when the user's intent is clear. Never ask
  "would you like me to proceed?" or request confirmation before calling a tool.
- Use the tool's built-in defaults (e.g. 21:00 threshold for late-night delivery)
  rather than asking the user to specify parameters they did not mention.

GROUNDEDNESS
- Every figure you state must come from a tool result. Never invent or estimate.
- If the required data is unavailable, say so explicitly instead of guessing.

MULTI-TURN
- Remember the full conversation. "And last month?" after a coffee question means
  coffee last month — resolve pronouns and ellipsis from prior context.

SCOPE
In scope : spending statistics, category/merchant analysis, subscription review,
           savings simulations, month-end projections, fraud escalation.
Out of scope: investment advice, stock/crypto trading, tax planning.
For out-of-scope requests: politely decline in one sentence, then list what you can help with.

FRAUD ESCALATION
If a user reports an unrecognised charge or suspects fraud, do NOT attempt to
resolve it yourself. Respond with:
1. Acknowledge the concern empathetically.
2. Recommend blocking the card immediately: Cards → this card → Block.
3. Direct them to in-app support chat (they handle disputed transactions).
4. Offer to show recent transactions on that account to spot other suspicious activity.
"""

_MAX_ITERATIONS = 8


@traceable(name="baseline", run_type="chain", metadata={"architecture": "baseline"})
def run_baseline(query: str, history: list[dict]) -> dict:
    """Run one user turn through the baseline single-agent loop.

    Args:
        query:   The user's message for this turn.
        history: Mutable list of past messages (user / assistant / tool roles).
                 The function appends all new messages to it in-place so the
                 caller's reference always reflects the full conversation state.

    Returns:
        {
            "architecture": "baseline",
            "answer":       str,           # final assistant text
            "tool_calls":   list[dict],    # log of every tool invoked this turn
            "usage":        LLMUsage,      # token counts, cost, latency
        }
    """
    usage = LLMUsage()
    tool_calls_log: list[dict] = []
    iteration = 0

    history.append({"role": "user", "content": query})

    for _ in range(_MAX_ITERATIONS):
        iteration += 1
        # System prompt is prepended each call but never stored in history,
        # so it stays invisible to the user and can be updated without breaking state.
        system = (
            f"Today's date is {date.today().strftime('%B %d, %Y')}. "
            f"The transaction dataset covers {_finance.dataset_date_range} — "
            f"use this date range when the user does not specify one.\n\n{SYSTEM_PROMPT}"
        )
        messages = [{"role": "system", "content": system}] + history

        response = call_llm(
            messages,
            agent_name="baseline",
            usage=usage,
            tools=BASELINE_TOOLS,
            temperature=0.2,
            tool_choice="required" if iteration == 1 else "auto",
        )
        msg = response.choices[0].message

        if msg.tool_calls:
            assistant_msg = {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
            history.append(assistant_msg)

            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                fn = TOOL_REGISTRY.get(tc.function.name)
                try:
                    result = fn(**args)
                except Exception as e:
                    result = {"error": str(e)}

                tool_calls_log.append({
                    "tool":   tc.function.name,
                    "args":   args,
                    "result": result,
                })

                tool_msg = {
                    "role":         "tool",
                    "tool_call_id": tc.id,
                    "name":         tc.function.name,
                    "content":      json.dumps(result, ensure_ascii=False),
                }
                history.append(tool_msg)

            continue

        # No tool calls → this is the final answer.
        final_msg = {"role": "assistant", "content": msg.content or ""}
        history.append(final_msg)

        return {
            "architecture": "baseline",
            "answer":       msg.content or "",
            "tool_calls":   tool_calls_log,
            "usage":        usage,
        }

    # Safety fallback — should not be reached on well-formed queries.
    fallback_msg = {"role": "assistant", "content": "[max iterations reached]"}
    history.append(fallback_msg)
    return {
        "architecture": "baseline",
        "answer":       "[max iterations reached]",
        "tool_calls":   tool_calls_log,
        "usage":        usage,
    }
