"""Streamlit UI — Personal Finance Coach demo."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv
load_dotenv()

# ── page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Personal Finance Coach",
    page_icon="💰",
    layout="wide",
)

# ── session state ─────────────────────────────────────────────────────────────

for _key, _val in {
    "crew_messages":     [],
    "baseline_messages": [],
    "crew_history":      [],
    "baseline_history":  [],
    "eval_results":      {},
}.items():
    if _key not in st.session_state:
        st.session_state[_key] = _val

# ── sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("💰 Finance Coach")
    architecture: str = st.selectbox(
        "Architecture",
        options=["crew", "baseline"],
        format_func=lambda x: "🤝 Multi-Agent Crew" if x == "crew" else "🤖 Single Agent",
    )
    if architecture == "crew":
        st.caption("Router → gemini-2.0-flash-lite\nSpecialists → gpt-4o-mini")
    else:
        st.caption("Model → gpt-4o-mini")

    st.divider()

    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state[f"{architecture}_messages"] = []
        st.session_state[f"{architecture}_history"]  = []
        st.rerun()

# ── helpers ───────────────────────────────────────────────────────────────────

def render_trace(trace: dict, expanded: bool = False) -> None:
    with st.expander("Trace", expanded=expanded):
        meta_parts = [
            f"⏱ {trace['latency_ms']:,} ms",
            f"in {trace['input_tokens']:,} · out {trace['output_tokens']:,} tok",
            f"${trace['cost_usd']:.4f}",
        ]
        if route := trace.get("route_decision"):
            meta_parts.append(f"route → **{route}**")
        st.caption("  |  ".join(meta_parts))

        if atc := trace.get("agent_tool_calls"):
            for agent, tools in atc.items():
                st.caption(f"**{agent}**: {', '.join(tools) or '—'}")
        elif tc := trace.get("tool_calls"):
            st.caption("tools: " + ", ".join(t["tool"] for t in tc))

        if cbd := trace.get("cost_breakdown_by_agent"):
            parts = "  |  ".join(f"**{a}** ${c:.4f}" for a, c in cbd.items())
            st.caption(f"cost by agent: {parts}")
        if (overhead := trace.get("inter_agent_overhead_pct")) is not None:
            st.caption(f"inter-agent overhead: {overhead}% of tokens")


# ── tabs ──────────────────────────────────────────────────────────────────────

tab_chat, tab_eval = st.tabs(["💬 Chat", "📊 Eval"])

# ── CHAT ──────────────────────────────────────────────────────────────────────

with tab_chat:
    messages      = st.session_state[f"{architecture}_messages"]
    agent_history = st.session_state[f"{architecture}_history"]

    # ── Input pinned at the top ────────────────────────────────────────────────
    with st.form("chat_form", clear_on_submit=True):
        col_in, col_btn = st.columns([5, 1])
        prompt    = col_in.text_input("q", label_visibility="collapsed",
                                      placeholder="Ask about your finances…")
        submitted = col_btn.form_submit_button("Send ↑", use_container_width=True)

    if submitted and prompt:
        messages.append({"role": "user", "content": prompt})

        with st.spinner("Thinking…"):
            t0 = time.time()
            if architecture == "crew":
                from src.agents.crew.crew import run_crew
                result = run_crew(prompt, agent_history)
            else:
                from src.agents.baseline import run_baseline
                result = run_baseline(prompt, agent_history)
            latency_ms = int((time.time() - t0) * 1000)

        answer = result.get("answer", "")
        usage  = result.get("usage")
        trace  = {
            "latency_ms":               latency_ms,
            "input_tokens":             usage.input_tokens  if usage else 0,
            "output_tokens":            usage.output_tokens if usage else 0,
            "cost_usd":                 usage.cost_usd      if usage else 0.0,
            "route_decision":           result.get("route_decision"),
            "agent_tool_calls":         result.get("agent_tool_calls"),
            "tool_calls":               result.get("tool_calls", []),
            "inter_agent_overhead_pct": result.get("inter_agent_overhead_pct"),
            "cost_breakdown_by_agent":  result.get("cost_breakdown_by_agent"),
        }
        messages.append({"role": "assistant", "content": answer, "trace": trace})

    # ── Messages below, newest first ──────────────────────────────────────────
    for i, msg in enumerate(reversed(messages)):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("trace"):
                render_trace(msg["trace"], expanded=(i == 0))

# ── EVAL ──────────────────────────────────────────────────────────────────────

with tab_eval:
    st.header("Golden Set Evaluation")

    # ── Local evaluation ───────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    run_base = c1.button("▶ Baseline",  use_container_width=True)
    run_crew = c2.button("▶ Crew",      use_container_width=True)
    run_both = c3.button("▶ Both",      use_container_width=True)

    archs_to_run: list[str] = []
    if run_base: archs_to_run = ["baseline"]
    elif run_crew: archs_to_run = ["crew"]
    elif run_both: archs_to_run = ["baseline", "crew"]

    # ── LangSmith evaluation ───────────────────────────────────────────────────
    st.divider()
    st.subheader("LangSmith Evaluation")

    ls_c1, ls_c2, ls_c3, ls_c4 = st.columns(4)
    ls_upload   = ls_c1.button("📤 Upload Dataset",  use_container_width=True)
    ls_baseline = ls_c2.button("▶ LS Baseline",      use_container_width=True)
    ls_crew_btn = ls_c3.button("▶ LS Crew",          use_container_width=True)
    ls_both_btn = ls_c4.button("▶ LS Both",          use_container_width=True)

    if ls_upload:
        from src.evaluation.langsmith_eval import LangSmithEval
        with st.spinner("Uploading golden set to LangSmith…"):
            url = LangSmithEval().upload_dataset()
        st.success(f"Dataset ready: {url}")

    ls_archs: list[str] = []
    if ls_baseline: ls_archs = ["baseline"]
    elif ls_crew_btn: ls_archs = ["crew"]
    elif ls_both_btn: ls_archs = ["baseline", "crew"]

    for ls_arch in ls_archs:
        from src.evaluation.langsmith_eval import LangSmithEval
        with st.spinner(f"Running LangSmith eval — {ls_arch} ({18} items)…"):
            url = LangSmithEval().run_eval(ls_arch)
        st.success(f"{ls_arch.upper()} experiment: {url}")

    if archs_to_run:
        from src.evaluation.run_evaluation import check_facts, GOLDEN_SET_PATH, Result
        golden = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))

        for arch in archs_to_run:
            if arch == "baseline":
                from src.agents.baseline import run_baseline as _runner
            else:
                from src.agents.crew.crew import run_crew as _runner  # type: ignore[assignment]

            st.subheader(f"Running {arch}…")
            progress_bar = st.progress(0.0)
            status_slot  = st.empty()
            results: list[Result] = []

            for idx, item in enumerate(golden):
                status_slot.caption(f"[{item['id']:02d}/{len(golden)}] {item['query'][:70]}")
                progress_bar.progress((idx + 1) / len(golden))

                history: list[dict] = []
                error = answer = route_decision = None
                latency_ms = input_tokens = output_tokens = 0
                cost_usd = 0.0

                try:
                    t0 = time.time()
                    res = _runner(item["query"], history)
                    latency_ms     = int((time.time() - t0) * 1000)
                    answer            = res.get("answer", "")
                    route_decision    = res.get("route_decision")
                    agent_tool_calls  = res.get("agent_tool_calls")
                    u = res.get("usage")
                    if u:
                        input_tokens  = u.input_tokens
                        output_tokens = u.output_tokens
                        cost_usd      = u.cost_usd
                except Exception as exc:
                    error = str(exc)

                facts       = item.get("expected_facts", [])
                facts_found = check_facts(answer or "", facts)

                results.append(Result(
                    item_id=item["id"],
                    query=item["query"],
                    architecture=arch,
                    answer=answer or "",
                    route_decision=route_decision,
                    expected_route=item.get("route"),
                    expected_facts=facts,
                    facts_found=facts_found,
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=cost_usd,
                    error=error,
                    agent_tool_calls=agent_tool_calls,
                ))

            st.session_state.eval_results[arch] = results
            status_slot.caption(f"Done ✓  ({len(results)} items)")

    # ── display results ────────────────────────────────────────────────────────

    if not st.session_state.eval_results:
        st.info("Run an evaluation above to see results.")
    else:
        import pandas as pd

        # Summary table
        st.subheader("Summary")
        summary_rows = []
        for arch, results in st.session_state.eval_results.items():
            ok       = [r for r in results if r.error is None]
            avg_lat  = sum(r.latency_ms for r in ok) / len(ok) if ok else 0
            tot_cost = sum(r.cost_usd for r in results)
            tot_toks = sum(r.input_tokens + r.output_tokens for r in results)
            avg_fact = sum(r.fact_score for r in ok) / len(ok) if ok else 0
            rc       = [r.route_correct for r in results if r.route_correct is not None]
            route_acc = sum(rc) / len(rc) if rc else None

            summary_rows.append({
                "Architecture": arch.upper(),
                "Tasks ok":     f"{len(ok)}/{len(results)}",
                "Avg latency":  f"{avg_lat:.0f} ms",
                "Total cost":   f"${tot_cost:.4f}",
                "Total tokens": f"{tot_toks:,}",
                "Fact score":   f"{avg_fact:.1%}",
                "Route acc":    f"{route_acc:.1%}" if route_acc is not None else "—",
            })
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)

        # Per-item results
        st.subheader("Per-item results")

        if len(st.session_state.eval_results) >= 2:
            # Side-by-side: baseline (B) vs crew (C)
            b_map = {r.item_id: r for r in st.session_state.eval_results.get("baseline", [])}
            c_map = {r.item_id: r for r in st.session_state.eval_results.get("crew", [])}
            all_ids = sorted(set(b_map) | set(c_map))

            def _facts(r: Result | None) -> str:
                if r is None: return "—"
                if r.error:   return "ERR"
                return f"{sum(r.facts_found)}/{len(r.expected_facts)}" if r.expected_facts else "n/a"

            def _route(r: Result | None) -> str:
                if r is None or r.route_correct is None: return "—"
                return "✓" if r.route_correct else f"✗ {r.route_decision}"

            def _lat(r: Result | None) -> str:
                return f"{r.latency_ms} ms" if r and not r.error else "—"

            def _cost(r: Result | None) -> str:
                return f"${r.cost_usd:.4f}" if r and not r.error else "—"

            rows = [
                {
                    "ID":       id_,
                    "Query":    (b_map.get(id_) or c_map[id_]).query[:50],
                    "B facts":  _facts(b_map.get(id_)),
                    "B lat":    _lat(b_map.get(id_)),
                    "B cost":   _cost(b_map.get(id_)),
                    "C facts":  _facts(c_map.get(id_)),
                    "C route":  _route(c_map.get(id_)),
                    "C lat":    _lat(c_map.get(id_)),
                    "C cost":   _cost(c_map.get(id_)),
                }
                for id_ in all_ids
            ]
        else:
            arch    = next(iter(st.session_state.eval_results))
            results = st.session_state.eval_results[arch]
            rows = [
                {
                    "ID":      r.item_id,
                    "Query":   r.query[:55],
                    "Facts":   f"{sum(r.facts_found)}/{len(r.expected_facts)}" if r.expected_facts else "n/a",
                    "Route":   "✓" if r.route_correct is True else (f"✗ {r.route_decision}" if r.route_correct is False else "—"),
                    "Latency": f"{r.latency_ms} ms",
                    "Cost":    f"${r.cost_usd:.4f}",
                    "Error":   r.error or "",
                }
                for r in results
            ]

        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

        # Expandable answers
        for arch, results in st.session_state.eval_results.items():
            with st.expander(f"{arch.upper()} — answers"):
                for r in results:
                    fact_icons = "  ".join(
                        ("✓ " if ok else "✗ ") + f
                        for f, ok in zip(r.expected_facts, r.facts_found)
                    )
                    st.markdown(f"**[{r.item_id}]** {r.query}")
                    if r.error:
                        st.error(r.error)
                    else:
                        st.markdown(r.answer)
                        if r.agent_tool_calls:
                            parts = [
                                f"**{agent}**: {', '.join(tools) or '—'}"
                                for agent, tools in r.agent_tool_calls.items()
                            ]
                            st.caption("agents: " + "  |  ".join(parts))
                        if fact_icons:
                            st.caption(fact_icons)
                    st.divider()
