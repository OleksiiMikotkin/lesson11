# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Personal Finance Coach — a homework assignment comparing a **multi-agent crew** (≥3 LangGraph agents) against a **single-agent baseline** for answering financial queries. The dataset is 842 synthetic transactions (Dec 2024–Nov 2025) in `starter/data/transactions.csv`.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Regenerate the transaction dataset (fixed seed=42, reproducible)
python starter/data/generate.py

# Run tool smoke tests
python src/tools/finance_tool_tester.py
```

No Makefile or test framework exists yet. LangSmith and Streamlit dependencies are not in `requirements.txt` and must be added when building those layers.

## Architecture

```
User Query
    ↓
[Query Router Agent]          # classifies intent, routes to specialist
    ├→ [Analytics Agent]      # "What?" questions — statistics, facts
    ├→ [Advisor Agent]        # "How?" questions — recommendations
    └→ [Fraud/Escalation Agent] # suspicious foreign charges, support routing
    ↓
[Response Synthesizer]
    ↓
Streamlit UI  ←→  LangSmith traces
```

### Data layer

`starter/data/transactions.csv` — 843 lines including header.

Schema: `date (ISO timestamp), merchant, amount (float, negative=expense/positive=income), currency (USD), category, account (main_debit|credit_card), recurring (bool)`

13 categories: `coffee`, `groceries`, `restaurants`, `delivery`, `transport`, `entertainment`, `shopping`, `health`, `subscriptions`, `utilities`, `salary`, `credit_payment`, `travel`.

### Embedded patterns agents must detect

- Forgotten subscription: Sportlife $15/month, last charged ~4 months ago
- Late-night delivery: ~60% of Glovo/Bolt Food/Uber Eats orders after 21:00
- Weekend spending spike: avg transaction ~50% higher Sat/Sun vs. weekdays
- Coffee ritual: $80–95/month, weekday mornings only
- Minimum credit card payments: 2 of 3 months only $50 paid
- Suspicious foreign charges: 2 large Booking.com and AliExpress transactions

### Tools (`src/tools/finance_tool.py`)

`FinanceTools` class. Currently implemented:
- `get_top_spending_categories(start_date, end_date, limit=5)` → `[{category, total}]`

Still needed (per README spec):
- `get_spending_by_merchant`, `get_transactions_by_category`, `get_recent_transactions`, `get_monthly_summary`, `calculate_recurring_expenses`, `detect_unusual_spending_patterns`

## What's Built vs. Missing

| Layer | Status |
|-------|--------|
| Transaction dataset + generator | Done |
| `FinanceTools` class (one method) | Partial |
| LangGraph multi-agent crew | Not started |
| Single-agent baseline | Not started |
| LangSmith tracing + evaluators | Not started |
| Streamlit UI | Not started |
| 15-item golden test set | Not started |

## Evaluation Requirements

Metrics to capture per task: `latency_p50`, `latency_p95`, `cost_per_task`, `tokens_per_task`, `success_rate`, `tool_selection_accuracy`, `groundedness`, `inter_agent_overhead_pct`.

Both crew and baseline must handle: expense statistics queries, savings recommendations, multi-step analysis, and edge cases (fraud detection, out-of-scope requests).
