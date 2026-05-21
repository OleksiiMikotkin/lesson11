"""Synthesizer agent — merges specialist findings into a final user-facing answer."""
from __future__ import annotations

from datetime import date

from langsmith import traceable

from src.llm import LLMUsage, call_llm

_SYSTEM = """You are a Personal Finance Coach in a mobile banking app.
You receive findings from specialist agents. Compose a single, coherent response.

TONE
- Friendly and informal. Empathetic for debt, overdraft, or fraud topics.
- Lead with the key number or fact, then explain. No filler sentences.
- Every recommendation must reference a specific number from the findings.
- Never give generic advice like "consider reducing dining out".

GROUNDEDNESS
- Only use figures present in the specialist findings. Never invent or estimate.

FRAUD ESCALATION (when escalation findings are present)
- Lead with empathy.
- Always include: (1) Cards → this card → Block, (2) in-app support chat for disputes.
- Show suspicious transactions found by the escalation agent.

OUT OF SCOPE
- Investment advice, stocks, crypto, tax planning: one-sentence decline, then list what you can help with.

STRUCTURE
- Missing agents = missing section. Do not mention agents that weren't called.
- If findings conflict, note it explicitly."""


@traceable(name="synthesizer", run_type="chain")
def run_synthesizer(
    resolved_query: str,
    analyst_result: dict | None,
    behavioral_result: dict | None,
    planning_result: dict | None,
    escalation_result: dict | None,
    usage: LLMUsage,
) -> str:
    today = date.today().strftime("%B %d, %Y")
    system = f"Today's date is {today}.\n\n{_SYSTEM}"

    active = [r for r in [analyst_result, behavioral_result, planning_result, escalation_result] if r]
    # if len(active) == 1 and active[0].get("complete"):
    #     return active[0]["answer"]

    sections = [f"User query: {resolved_query}"]
    if analyst_result:
        sections.append(f"Analyst findings:\n{analyst_result['answer']}")
    if behavioral_result:
        sections.append(f"Behavioral findings:\n{behavioral_result['answer']}")
    if planning_result:
        sections.append(f"Planning findings:\n{planning_result['answer']}")
    if escalation_result:
        sections.append(f"Escalation findings:\n{escalation_result['answer']}")
    sections.append("Compose the final response to the user.")

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(sections)},
    ]
    response = call_llm(messages, agent_name="synthesizer", usage=usage, temperature=0.2)
    return response.choices[0].message.content or ""
