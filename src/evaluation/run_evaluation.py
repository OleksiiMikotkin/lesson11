#!/usr/bin/env python3
"""
Evaluate baseline and crew against the 20-item golden set.

Usage:
    python src/evaluation/run_evaluation.py

Select mode at the prompt:
    1 - baseline only
    2 - crew only
    3 - both

Results are printed as a table and saved to src/evaluation/eval_results.json.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Ensure project root is on sys.path when the script is run directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from dotenv import load_dotenv

load_dotenv()

GOLDEN_SET_PATH = Path(__file__).parent / "golden_set.json"
RESULTS_PATH = Path(__file__).parent / "eval_results.json"


@dataclass
class Result:
    item_id: int
    query: str
    architecture: str
    answer: str
    route_decision: str | None
    expected_route: str | None
    expected_facts: list[str]
    facts_found: list[bool]
    latency_ms: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    error: str | None = None
    agent_tool_calls: dict | None = None

    @property
    def fact_score(self) -> float:
        if not self.expected_facts:
            return 1.0
        return sum(self.facts_found) / len(self.expected_facts)

    @property
    def route_correct(self) -> bool | None:
        if self.expected_route is None or self.route_decision is None:
            return None
        return self.route_decision == self.expected_route


def check_facts(answer: str, facts: list[str]) -> list[bool]:
    normalized = answer.lower().replace(",", "")
    return [f.lower().replace(",", "") in normalized for f in facts]


def evaluate(architecture: str) -> list[Result]:
    if architecture == "baseline":
        from src.agents.baseline import run_baseline as runner
    else:
        from src.agents.crew.crew import run_crew as runner

    golden = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    results: list[Result] = []

    for item in golden:
        label = f"[{item['id']:02d}] {item['query'][:55]}"
        print(f"  {label:<60}", end="", flush=True)

        history: list[dict] = []
        error = None
        answer = ""
        route_decision = None
        agent_tool_calls: dict | None = None
        flat_tool_calls: list = []
        latency_ms = 0
        input_tokens = output_tokens = 0
        cost_usd = 0.0

        try:
            start = time.time()
            result = runner(item["query"], history)
            latency_ms = int((time.time() - start) * 1000)

            answer = result.get("answer", "")
            route_decision = result.get("route_decision")
            agent_tool_calls = result.get("agent_tool_calls")  # crew only
            flat_tool_calls = result.get("tool_calls", [])     # baseline fallback
            usage = result.get("usage")
            if usage:
                input_tokens = usage.input_tokens
                output_tokens = usage.output_tokens
                cost_usd = usage.cost_usd

        except Exception as exc:
            error = str(exc)
            print(f"ERROR: {exc}")

        facts = item.get("expected_facts", [])
        facts_found = check_facts(answer, facts) if answer else [False] * len(facts)

        if error is None:
            score = f"{sum(facts_found)}/{len(facts)}" if facts else "n/a"
            route_tag = ""
            if item.get("route") and route_decision:
                route_tag = " route=ok" if route_decision == item["route"] else f" route=WRONG({route_decision})"
            print(f"facts={score:<5} {latency_ms:>5}ms  ${cost_usd:.4f}{route_tag}")
            if agent_tool_calls:
                parts = [
                    f"{agent}: {', '.join(tools) or '—'}"
                    for agent, tools in agent_tool_calls.items()
                ]
                print(f"  {'':60}{' | '.join(parts)}")
            elif flat_tool_calls:
                tools = ", ".join(tc["tool"] for tc in flat_tool_calls)
                print(f"  {'':60}{tools}")

        results.append(Result(
            item_id=item["id"],
            query=item["query"],
            architecture=architecture,
            answer=answer,
            route_decision=route_decision,
            expected_route=item.get("route"),
            expected_facts=facts,
            facts_found=facts_found,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            error=error,
        ))

    return results


def print_summary(results: list[Result], architecture: str) -> None:
    total = len(results)
    ok = [r for r in results if r.error is None]

    avg_latency = sum(r.latency_ms for r in ok) / len(ok) if ok else 0
    total_cost = sum(r.cost_usd for r in results)
    total_tokens = sum(r.input_tokens + r.output_tokens for r in results)
    avg_fact = sum(r.fact_score for r in ok) / len(ok) if ok else 0

    route_checks = [r.route_correct for r in results if r.route_correct is not None]
    route_acc = sum(route_checks) / len(route_checks) if route_checks else None

    print(f"\n{'='*65}")
    print(f"  {architecture.upper()}  ({len(ok)}/{total} succeeded)")
    print(f"{'='*65}")
    print(f"  Avg latency   : {avg_latency:>7.0f} ms")
    print(f"  Total cost    : ${total_cost:.4f}")
    print(f"  Total tokens  : {total_tokens:>8,}")
    print(f"  Fact score    : {avg_fact:>7.1%}  (keyword match in answer)")
    if route_acc is not None:
        print(f"  Route accuracy: {route_acc:>7.1%}  ({len(route_checks)} routable items)")

    print(f"\n  {'ID':>2}  {'Facts':>6}  {'Route':>12}  {'ms':>6}  {'$':>7}  Query")
    print(f"  {'--':>2}  {'------':>6}  {'------------':>12}  {'------':>6}  {'-------':>7}  {'---'}")
    for r in results:
        fact_str = f"{sum(r.facts_found)}/{len(r.expected_facts)}" if r.expected_facts else "n/a"
        if r.route_correct is True:
            route_str = "ok"
        elif r.route_correct is False:
            route_str = r.route_decision or "?"
        elif r.error:
            route_str = "ERROR"
        else:
            route_str = "-"
        print(
            f"  {r.item_id:>2}  {fact_str:>6}  {route_str:>12}  {r.latency_ms:>6}  ${r.cost_usd:.4f}  {r.query[:42]}"
        )
        if r.answer:
            # Show which expected facts were found (✓) or missed (✗)
            fact_tags = " ".join(
                f"✓{f}" if found else f"✗{f}"
                for f, found in zip(r.expected_facts, r.facts_found)
            )
            print(f"      A: {r.answer[:120]}")
            if fact_tags:
                print(f"         facts: {fact_tags}")


def save_results(all_results: dict[str, list[Result]]) -> None:
    out: dict[str, list[dict]] = {}
    for arch, results in all_results.items():
        out[arch] = [
            {
                "id": r.item_id,
                "query": r.query,
                "answer": r.answer,
                "route_decision": r.route_decision,
                "expected_route": r.expected_route,
                "route_correct": r.route_correct,
                "fact_score": round(r.fact_score, 3),
                "expected_facts": r.expected_facts,
                "facts_found": r.facts_found,
                "latency_ms": r.latency_ms,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "cost_usd": round(r.cost_usd, 6),
                "error": r.error,
            }
            for r in results
        ]
    RESULTS_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults saved → {RESULTS_PATH}")


def main() -> None:
    print("Golden Set Evaluation")
    print("  1  baseline only")
    print("  2  crew only")
    print("  3  both\n")
    mode = input("Select mode: ").strip()

    if mode == "1":
        archs = ["baseline"]
    elif mode == "2":
        archs = ["crew"]
    elif mode == "3":
        archs = ["baseline", "crew"]
    else:
        print("Invalid selection.")
        sys.exit(1)

    all_results: dict[str, list[Result]] = {}
    for arch in archs:
        print(f"\nRunning {arch} queries...\n")
        all_results[arch] = evaluate(arch)
        print_summary(all_results[arch], arch)

    save_results(all_results)


if __name__ == "__main__":
    main()
