"""OpenAI-compatible function schemas for each agent.

Each agent receives its own tool list. Shared tools are defined once
and referenced in multiple per-agent collections.
"""

# ── Valid field values (for enum constraints) ────────────────────────────────

_CATEGORIES = [
    "coffee", "groceries", "restaurants", "delivery", "transport",
    "entertainment", "shopping", "health", "subscriptions", "utilities",
    "salary", "credit_payment", "travel",
]

_ACCOUNTS = ["main_debit", "credit_card"]

# ── Shared tools ─────────────────────────────────────────────────────────────

GET_TRANSACTIONS_IN_PERIOD = {
    "type": "function",
    "function": {
        "name": "get_transactions_in_period",
        "description": (
            "Return all transactions in a date range with optional filters. "
            "Use this as the primary raw-data source for any date-scoped question. "
            "Also use this to find the most recent transaction from a specific merchant "
            "(e.g. 'last Netflix payment') — set a broad date range such as the past 12 months "
            "and pass the merchant name; sort by date to find the most recent one."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string", "description": "Inclusive start date, YYYY-MM-DD."},
                "end_date":   {"type": "string", "description": "Inclusive end date, YYYY-MM-DD."},
                "category":   {"type": "string", "enum": _CATEGORIES, "description": "Optional category filter."},
                "account":    {"type": "string", "enum": _ACCOUNTS,   "description": "Optional account filter."},
                "merchant":   {"type": "string", "description": "Optional merchant substring filter, case-insensitive (e.g. 'netflix' matches 'Netflix Premium')."},
            },
            "required": ["start_date", "end_date"],
        },
    },
}

GET_RECENT_TRANSACTIONS = {
    "type": "function",
    "function": {
        "name": "get_recent_transactions",
        "description": (
            "Return the N most recent transactions, newest first. "
            "Use when the user asks about recent activity without specifying a date range."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "limit":   {"type": "integer", "description": "Number of transactions to return. Default 10."},
                "account": {"type": "string", "enum": _ACCOUNTS, "description": "Optional account filter."},
            },
            "required": [],
        },
    },
}

GET_SPENDING_BY_CATEGORY = {
    "type": "function",
    "function": {
        "name": "get_spending_by_category",
        "description": (
            "Return total amount, transaction count, and average transaction size "
            "for a single category within a date range. "
            "Works for both expense categories (e.g. 'coffee', 'delivery') and "
            "income categories ('salary', 'credit_payment'). "
            "Use when the user asks about a specific category in detail, including salary/income."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string", "description": "Inclusive start date, YYYY-MM-DD."},
                "end_date":   {"type": "string", "description": "Inclusive end date, YYYY-MM-DD."},
                "category":   {"type": "string", "enum": _CATEGORIES, "description": "Category to analyse."},
            },
            "required": ["start_date", "end_date", "category"],
        },
    },
}

GET_SPENDING_BY_MERCHANT = {
    "type": "function",
    "function": {
        "name": "get_spending_by_merchant",
        "description": (
            "Return merchants ranked by total spend within a date range. "
            "Use when the user asks where exactly their money goes, or to identify "
            "which specific store/service is the biggest cost driver."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string", "description": "Inclusive start date, YYYY-MM-DD."},
                "end_date":   {"type": "string", "description": "Inclusive end date, YYYY-MM-DD."},
                "limit":      {"type": "integer", "description": "Max merchants to return. Default 10."},
            },
            "required": ["start_date", "end_date"],
        },
    },
}

# ── Analyst-only tools ───────────────────────────────────────────────────────

GET_TOP_CATEGORIES = {
    "type": "function",
    "function": {
        "name": "get_top_categories",
        "description": (
            "Return the highest-spending categories within a date range, ranked by total. "
            "Use for overview questions like 'where do I spend the most?'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string", "description": "Inclusive start date, YYYY-MM-DD."},
                "end_date":   {"type": "string", "description": "Inclusive end date, YYYY-MM-DD."},
                "limit":      {"type": "integer", "description": "Max categories to return. Default 5."},
            },
            "required": ["start_date", "end_date"],
        },
    },
}

# ── Behavioral-only tools ────────────────────────────────────────────────────

DETECT_SUBSCRIPTIONS = {
    "type": "function",
    "function": {
        "name": "detect_subscriptions",
        "description": (
            "Return all recurring subscription charges found in the transaction history, "
            "including merchant, amount, and frequency. "
            "Use when the user asks what subscriptions they are paying for."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

DETECT_FORGOTTEN_SUBSCRIPTIONS = {
    "type": "function",
    "function": {
        "name": "detect_forgotten_subscriptions",
        "description": (
            "Identify subscriptions that were charged regularly in the past but have "
            "gone silent for an unusually long time — likely forgotten or inactive. "
            "Use when the user asks about wasted money or unused subscriptions."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

ANALYZE_LATE_NIGHT_DELIVERY = {
    "type": "function",
    "function": {
        "name": "analyze_late_night_delivery",
        "description": (
            "Analyse delivery orders (Glovo, Bolt Food, Uber Eats, etc.) and report "
            "what share are placed after 21:00, and how much extra is spent versus "
            "daytime orders. Use when the user asks about delivery habits or impulse spending."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

ANALYZE_WEEKEND_SPENDING = {
    "type": "function",
    "function": {
        "name": "analyze_weekend_spending",
        "description": (
            "Compare average transaction size and total spend on weekdays vs. weekends. "
            "Use when the user asks why their spending is higher on certain days, or "
            "wants to understand their weekend habits."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

ANALYZE_COFFEE_HABIT = {
    "type": "function",
    "function": {
        "name": "analyze_coffee_habit",
        "description": (
            "Analyse coffee spending patterns: monthly average spend, share of purchases "
            "made in the morning (before 12:00) and on weekdays, and top coffee merchants. "
            "Use when the user asks about their coffee habit, routine, or daily spending pattern."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

# ── Planning-only tools ───────────────────────────────────────────────────────

SIMULATE_SAVINGS = {
    "type": "function",
    "function": {
        "name": "simulate_savings",
        "description": (
            "Calculate how much the user would save per month and per year if they reduced "
            "spending in a given category by a given percentage. "
            "Use when the user asks 'what if I cut back on X?' or wants a savings target. "
            "To calculate savings from cancelling a single subscription or merchant "
            "(e.g. 'how much would I save cancelling Netflix?'), pass merchant='Netflix' "
            "and reduction_pct=100."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "category":      {"type": "string", "enum": _CATEGORIES, "description": "Category to reduce."},
                "reduction_pct": {
                    "type": "number",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Percentage reduction to simulate (e.g. 30 means cut by 30%).",
                },
                "merchant": {
                    "type": "string",
                    "description": (
                        "Optional merchant substring filter (case-insensitive). "
                        "Use to scope the simulation to a single merchant or subscription "
                        "(e.g. 'Netflix', 'Spotify'). Omit to simulate the entire category."
                    ),
                },
            },
            "required": ["category", "reduction_pct"],
        },
    },
}

PROJECT_MONTH_END_BALANCE = {
    "type": "function",
    "function": {
        "name": "project_month_end_balance",
        "description": (
            "Project the estimated balance at the end of the current month based on "
            "income received so far, expenses to date, and known upcoming recurring charges. "
            "Use when the user asks 'will I make it to the end of the month?' or "
            "wants a forward-looking balance estimate."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

# ── Escalation-only tools ─────────────────────────────────────────────────────

DETECT_SUSPICIOUS_TRANSACTIONS = {
    "type": "function",
    "function": {
        "name": "detect_suspicious_transactions",
        "description": (
            "Identify transactions that look potentially fraudulent: large foreign charges, "
            "unknown merchants, or amounts inconsistent with normal spending patterns. "
            "Use when the user reports an unrecognised charge or asks about account security."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

# ── Per-agent tool collections ────────────────────────────────────────────────

ANALYST_TOOLS = [
    GET_TOP_CATEGORIES,
    GET_TRANSACTIONS_IN_PERIOD,
    GET_SPENDING_BY_CATEGORY,
    GET_SPENDING_BY_MERCHANT,
    GET_RECENT_TRANSACTIONS,
]

BEHAVIORAL_TOOLS = [
    GET_TRANSACTIONS_IN_PERIOD,   # shared: needed to validate / enrich pattern findings
    GET_SPENDING_BY_MERCHANT,     # shared: confirm which merchant drives a pattern
    DETECT_SUBSCRIPTIONS,
    DETECT_FORGOTTEN_SUBSCRIPTIONS,
    ANALYZE_LATE_NIGHT_DELIVERY,
    ANALYZE_WEEKEND_SPENDING,
    ANALYZE_COFFEE_HABIT,
]

PLANNING_TOOLS = [
    GET_TOP_CATEGORIES,       # overview: find top spenders before simulating
    SIMULATE_SAVINGS,
    PROJECT_MONTH_END_BALANCE,
]

ESCALATION_TOOLS = [
    GET_RECENT_TRANSACTIONS,      # shared: surface the suspicious charges in context
    DETECT_SUSPICIOUS_TRANSACTIONS,
]

# Baseline single-agent receives all tools
BASELINE_TOOLS = (
    ANALYST_TOOLS
    + [t for t in BEHAVIORAL_TOOLS  if t not in ANALYST_TOOLS]
    + [t for t in PLANNING_TOOLS    if t not in ANALYST_TOOLS]
    + [t for t in ESCALATION_TOOLS  if t not in ANALYST_TOOLS]
)
