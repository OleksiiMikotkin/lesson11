import pandas as pd
from pathlib import Path


DEFAULT_CSV = Path(__file__).parent.parent.parent / "starter" / "data" / "transactions.csv"


class FinanceTools:
    def __init__(self, file_path: str | Path = DEFAULT_CSV):
        self._df = pd.read_csv(file_path, parse_dates=["date"])

    @property
    def dataset_date_range(self) -> str:
        """Date range hint for system prompts, including ISO dates for use in tool calls."""
        start = self._df["date"].min()
        end = self._df["date"].max()
        return (
            f"{start.strftime('%B %Y')} through {end.strftime('%B %Y')} "
            f"(start_date='{start.strftime('%Y-%m-%d')}', end_date='{end.strftime('%Y-%m-%d')}')"
        )

    def _date_mask(self, start_date: str, end_date: str) -> pd.Series:
        # end_date is treated as fully inclusive: '2025-09-30' includes all
        # transactions on that day regardless of their time component.
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date) + pd.Timedelta(days=1)
        return (self._df["date"] >= start) & (self._df["date"] < end)

    # ── Analyst agent tools ──────────────────────────────────────────────────

    def get_top_categories(
        self,
        start_date: str,
        end_date: str,
        limit: int = 5,
    ) -> list[dict]:
        """Return categories sorted by total spend descending within the date range.

        Args:
            start_date: Inclusive start date, YYYY-MM-DD.
            end_date:   Inclusive end date, YYYY-MM-DD.
            limit:      Max number of categories to return.

        Returns:
            List of {"category": str, "total": float}, largest spend first.
        """
        mask = self._date_mask(start_date, end_date) & (self._df["amount"] < 0)
        result = (
            self._df[mask]
            .groupby("category")["amount"]
            .sum()
            .abs()
            .round(2)
            .sort_values(ascending=False)
            .head(limit)
            .reset_index()
            .rename(columns={"amount": "total"})
        )
        return result.to_dict(orient="records")

    def get_transactions_in_period(
        self,
        start_date: str,
        end_date: str,
        category: str | None = None,
        account: str | None = None,
        merchant: str | None = None,
    ) -> list[dict]:
        """Return all transactions in a date range with optional filters.

        Args:
            start_date: Inclusive start date, YYYY-MM-DD.
            end_date:   Inclusive end date, YYYY-MM-DD.
            category:   Optional category filter (e.g. "coffee", "groceries").
            account:    Optional account filter ("main_debit" or "credit_card").
            merchant:   Optional merchant substring filter, case-insensitive
                        (e.g. "netflix" matches "Netflix Premium").

        Returns:
            List of transaction dicts with keys: date, merchant, amount, currency,
            category, account, recurring.
        """
        mask = self._date_mask(start_date, end_date)
        if category:
            mask &= self._df["category"] == category
        if account:
            mask &= self._df["account"] == account
        if merchant:
            mask &= self._df["merchant"].str.contains(merchant, case=False, na=False)
        result = self._df[mask].copy()
        result["date"] = result["date"].dt.strftime("%Y-%m-%d")
        result["amount"] = result["amount"].round(2)
        return result.to_dict(orient="records")

    def get_spending_by_category(
        self,
        start_date: str,
        end_date: str,
        category: str,
    ) -> dict:
        """Return total spend, transaction count, and average for a specific category.

        Args:
            start_date: Inclusive start date, YYYY-MM-DD.
            end_date:   Inclusive end date, YYYY-MM-DD.
            category:   Category to analyse (e.g. "coffee", "delivery").

        Returns:
            {"category": str, "total": float, "count": int, "average": float}
        """
        _INCOME_CATEGORIES = {"salary", "credit_payment"}
        amount_filter = (
            self._df["amount"] > 0
            if category in _INCOME_CATEGORIES
            else self._df["amount"] < 0
        )
        mask = (
            self._date_mask(start_date, end_date)
            & (self._df["category"] == category)
            & amount_filter
        )
        subset = self._df[mask]
        if subset.empty:
            ds_start = self._df["date"].min().strftime("%Y-%m-%d")
            ds_end = self._df["date"].max().strftime("%Y-%m-%d")
            return {
                "category": category, "total": 0.0, "count": 0, "average": 0.0,
                "note": f"No data found. Dataset covers {ds_start} to {ds_end}; the requested range may fall outside it.",
            }
        total = round(float(subset["amount"].abs().sum()), 2)
        count = len(subset)
        return {"category": category, "total": total, "count": count, "average": round(total / count, 2)}

    def get_spending_by_merchant(
        self,
        start_date: str,
        end_date: str,
        limit: int = 10,
    ) -> list[dict]:
        """Return merchants sorted by total spend descending within the date range.

        Args:
            start_date: Inclusive start date, YYYY-MM-DD.
            end_date:   Inclusive end date, YYYY-MM-DD.
            limit:      Max number of merchants to return.

        Returns:
            List of {"merchant": str, "total": float}, largest spend first.
        """
        mask = self._date_mask(start_date, end_date) & (self._df["amount"] < 0)
        result = (
            self._df[mask]
            .groupby("merchant")["amount"]
            .sum()
            .abs()
            .round(2)
            .sort_values(ascending=False)
            .head(limit)
            .reset_index()
            .rename(columns={"amount": "total"})
        )
        return result.to_dict(orient="records")

    def get_recent_transactions(
        self,
        limit: int = 10,
        account: str | None = None,
    ) -> list[dict]:
        """Return the most recent transactions, optionally filtered by account.

        Args:
            limit:   Number of transactions to return.
            account: Optional account filter ("main_debit" or "credit_card").

        Returns:
            List of transaction dicts ordered newest first.
        """
        mask = pd.Series(True, index=self._df.index)
        if account:
            mask = self._df["account"] == account
        result = (
            self._df[mask]
            .sort_values("date", ascending=False)
            .head(limit)
            .copy()
        )
        result["date"] = result["date"].dt.strftime("%Y-%m-%d")
        result["amount"] = result["amount"].round(2)
        return result.to_dict(orient="records")

    # ── Behavioral agent tools ───────────────────────────────────────────────

    def detect_subscriptions(self) -> list[dict]:
        """Return all active recurring subscriptions found in transaction history.

        Returns:
            List of {"merchant", "last_payment_date", "typical_amount",
            "payment_count", "category"}, sorted by last payment date descending.
        """
        mask = (self._df["recurring"] == True) & (self._df["amount"] < 0)  # noqa: E712
        sub_df = self._df[mask]
        if sub_df.empty:
            return []

        result = []
        for merchant, group in sub_df.groupby("merchant"):
            last_date = group["date"].max()
            result.append({
                "merchant":          merchant,
                "last_payment_date": last_date.strftime("%Y-%m-%d"),
                "typical_amount":    round(float(group["amount"].median()) * -1, 2),
                "payment_count":     len(group),
                "category":          group["category"].mode().iloc[0],
            })

        return sorted(result, key=lambda x: x["last_payment_date"], reverse=True)

    def detect_forgotten_subscriptions(self, inactive_days: int = 60) -> list[dict]:
        """Return subscriptions that went silent well before the dataset's end date.

        Uses the dataset's latest transaction date as the reference point (not
        today) so results are stable regardless of when the tool is called.

        Args:
            inactive_days: Minimum days without a charge to be considered forgotten.
                           Default 60 (~2 missed monthly billing cycles).

        Returns:
            Subset of detect_subscriptions() where last_payment_date is more than
            inactive_days before the dataset end, with an added "days_inactive" field.
        """
        subscriptions = self.detect_subscriptions()
        if not subscriptions:
            return []

        dataset_end = self._df["date"].max()
        cutoff = dataset_end - pd.Timedelta(days=inactive_days)

        forgotten = []
        for s in subscriptions:
            last = pd.Timestamp(s["last_payment_date"])
            if last < cutoff and s["payment_count"] >= 2:
                forgotten.append({
                    **s,
                    "days_inactive": (dataset_end - last).days,
                })

        return sorted(forgotten, key=lambda x: x["days_inactive"], reverse=True)

    def analyze_late_night_delivery(self) -> dict:
        """Analyse delivery orders and report the share placed after 21:00.

        Returns:
            {total_orders, late_night_orders, late_night_pct, total_spend_usd,
             late_night_spend_usd, avg_late_order_usd, avg_daytime_order_usd}
        """
        delivery = self._df[self._df["category"] == "delivery"].copy()
        if delivery.empty:
            return {"total_orders": 0, "late_night_orders": 0}

        late = delivery[delivery["date"].dt.hour >= 21]
        daytime = delivery[delivery["date"].dt.hour < 21]

        total_orders = len(delivery)
        late_orders = len(late)
        total_spend = round(float(delivery["amount"].sum()) * -1, 2)
        late_spend = round(float(late["amount"].sum()) * -1, 2)
        daytime_spend = round(total_spend - late_spend, 2)

        return {
            "total_orders":          total_orders,
            "late_night_orders":     late_orders,
            "late_night_pct":        round(late_orders / total_orders * 100, 1),
            "total_spend_usd":       total_spend,
            "late_night_spend_usd":  late_spend,
            "avg_late_order_usd":    round(late_spend / late_orders, 2) if late_orders else 0.0,
            "avg_daytime_order_usd": round(daytime_spend / len(daytime), 2) if len(daytime) else 0.0,
        }

    def analyze_weekend_spending(self) -> dict:
        """Compare average transaction size and total spend on weekdays vs. weekends.

        Returns:
            {weekday_avg_usd, weekend_avg_usd, weekend_spike_pct,
             weekday_total_usd, weekend_total_usd,
             weekday_tx_count, weekend_tx_count}
        """
        expenses = self._df[self._df["amount"] < 0].copy()
        expenses["dow"] = expenses["date"].dt.dayofweek  # 0=Mon … 6=Sun

        weekday = expenses[expenses["dow"] < 5]
        weekend = expenses[expenses["dow"] >= 5]

        wd_avg = round(float(weekday["amount"].mean()) * -1, 2) if len(weekday) else 0.0
        we_avg = round(float(weekend["amount"].mean()) * -1, 2) if len(weekend) else 0.0
        spike_pct = round((we_avg - wd_avg) / wd_avg * 100, 1) if wd_avg else 0.0

        return {
            "weekday_avg_usd":    wd_avg,
            "weekend_avg_usd":    we_avg,
            "weekend_spike_pct":  spike_pct,
            "weekday_total_usd":  round(float(weekday["amount"].sum()) * -1, 2),
            "weekend_total_usd":  round(float(weekend["amount"].sum()) * -1, 2),
            "weekday_tx_count":   len(weekday),
            "weekend_tx_count":   len(weekend),
        }

    def analyze_coffee_habit(self) -> dict:
        """Analyse coffee spending patterns: monthly average, time-of-day, day-of-week, top merchants.

        Returns:
            {monthly_avg_usd, months_of_data, morning_pct (before 12:00),
             weekday_pct, top_merchants, total_spend_usd, transaction_count}
        """
        coffee = self._df[(self._df["category"] == "coffee") & (self._df["amount"] < 0)].copy()
        if coffee.empty:
            return {"error": "No coffee transactions found."}

        coffee["hour"] = coffee["date"].dt.hour
        coffee["dow"] = coffee["date"].dt.dayofweek  # 0=Mon … 6=Sun

        total = len(coffee)
        morning = int((coffee["hour"] < 12).sum())
        weekday = int((coffee["dow"] < 5).sum())

        monthly = coffee.groupby(coffee["date"].dt.to_period("M"))["amount"].sum().abs()
        monthly_avg = round(float(monthly.mean()), 2)

        top_merchants = (
            coffee.groupby("merchant")["amount"]
            .sum()
            .abs()
            .round(2)
            .sort_values(ascending=False)
            .head(3)
            .reset_index()
            .rename(columns={"amount": "total"})
            .to_dict(orient="records")
        )

        return {
            "monthly_avg_usd":   monthly_avg,
            "months_of_data":    len(monthly),
            "morning_pct":       round(morning / total * 100, 1),
            "weekday_pct":       round(weekday / total * 100, 1),
            "top_merchants":     top_merchants,
            "total_spend_usd":   round(float(coffee["amount"].sum()) * -1, 2),
            "transaction_count": total,
        }

    # ── Planning agent tools ─────────────────────────────────────────────────

    def simulate_savings(self, category: str, reduction_pct: float, merchant: str | None = None) -> dict:
        """Calculate monthly and annual savings from reducing a category by a percentage.

        Args:
            category:      Spending category to reduce.
            reduction_pct: Percentage cut to simulate (1–100).
            merchant:      Optional merchant substring filter (case-insensitive).
                           Use to scope the simulation to a single subscription or store
                           (e.g. merchant="Netflix" to calculate savings from cancelling only Netflix).

        Returns:
            {category, reduction_pct, monthly_avg_usd, monthly_saving_usd,
             annual_saving_usd, months_of_data}
        """
        mask = (self._df["category"] == category) & (self._df["amount"] < 0)
        if merchant:
            mask &= self._df["merchant"].str.contains(merchant, case=False, na=False)
        expenses = self._df[mask]
        if expenses.empty:
            return {"category": category, "error": "No expenses found in this category."}

        monthly = (
            expenses.groupby(expenses["date"].dt.to_period("M"))["amount"]
            .sum()
            .abs()
        )
        monthly_avg = round(float(monthly.mean()), 2)
        monthly_saving = round(monthly_avg * reduction_pct / 100, 2)

        return {
            "category":          category,
            "reduction_pct":     reduction_pct,
            "monthly_avg_usd":   monthly_avg,
            "monthly_saving_usd": monthly_saving,
            "annual_saving_usd": round(monthly_saving * 12, 2),
            "months_of_data":    len(monthly),
        }

    def project_month_end_balance(self) -> dict:
        """Project net cash flow to end of the current (most recent) month.

        Compares income received vs expenses so far, then adds upcoming recurring
        charges AND income that appeared last month but haven't posted yet this month.

        Returns:
            {month, reference_date, income_usd, expenses_so_far_usd,
             net_so_far_usd, upcoming_recurring_usd, upcoming_income_usd,
             upcoming_items, projected_net_usd}
        """
        dataset_end = self._df["date"].max()
        month_start = dataset_end.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

        this_month = self._df[
            (self._df["date"] >= month_start) & (self._df["date"] <= dataset_end)
        ]

        income = round(float(this_month[this_month["amount"] > 0]["amount"].sum()), 2)
        expenses = round(float(this_month[this_month["amount"] < 0]["amount"].sum()) * -1, 2)

        last_month_end = month_start - pd.Timedelta(seconds=1)
        last_month_start = last_month_end.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        paid_this_month = set(this_month["merchant"].unique())

        last_month_recurring = self._df[
            (self._df["date"] >= last_month_start)
            & (self._df["date"] <= last_month_end)
            & (self._df["recurring"] == True)  # noqa: E712
        ]
        not_posted = last_month_recurring[
            ~last_month_recurring["merchant"].isin(paid_this_month)
        ]

        # Upcoming expenses (negative amounts)
        upcoming_expenses = not_posted[not_posted["amount"] < 0]
        upcoming_total = round(float(upcoming_expenses["amount"].sum()) * -1, 2)
        upcoming_items = (
            upcoming_expenses.groupby("merchant")["amount"]
            .sum()
            .abs()
            .round(2)
            .reset_index()
            .rename(columns={"amount": "total"})
            .to_dict(orient="records")
        )

        # Upcoming income (salary and other recurring credits not yet posted)
        upcoming_income_df = not_posted[not_posted["amount"] > 0]
        upcoming_income = round(float(upcoming_income_df["amount"].sum()), 2)

        projected_net = round(income + upcoming_income - expenses - upcoming_total, 2)

        return {
            "month":                  month_start.strftime("%Y-%m"),
            "reference_date":         dataset_end.strftime("%Y-%m-%d"),
            "income_usd":             income,
            "expenses_so_far_usd":    expenses,
            "net_so_far_usd":         round(income - expenses, 2),
            "upcoming_recurring_usd": upcoming_total,
            "upcoming_income_usd":    upcoming_income,
            "upcoming_items":         upcoming_items,
            "projected_net_usd":      projected_net,
        }

    # ── Escalation agent tools ───────────────────────────────────────────────

    def detect_suspicious_transactions(self) -> list[dict]:
        """Flag credit-card expenses that are outliers relative to overall spending.

        Threshold is derived from ALL non-recurring expenses (mean - 2σ), so it
        reflects what a "normal" transaction looks like across the full dataset.
        Only credit-card, non-recurring charges are surfaced as candidates for fraud.

        Returns:
            List of suspicious transactions with date, merchant, amount, category.
            Empty list if no outliers found.
        """
        all_expenses = self._df[
            (self._df["amount"] < 0) & (self._df["recurring"] == False)  # noqa: E712
        ]
        if len(all_expenses) < 5:
            return []

        mean = all_expenses["amount"].mean()
        std = all_expenses["amount"].std()
        threshold = mean - 2 * std  # more negative = larger charge

        # Apply threshold only to credit-card non-recurring charges
        cc_mask = (
            (self._df["account"] == "credit_card")
            & (self._df["amount"] < 0)
            & (self._df["recurring"] == False)  # noqa: E712
        )
        suspicious = self._df[cc_mask & (self._df["amount"] < threshold)].copy()
        if suspicious.empty:
            return []

        suspicious["date"] = suspicious["date"].dt.strftime("%Y-%m-%d %H:%M")
        suspicious["amount"] = suspicious["amount"].round(2)
        return suspicious[["date", "merchant", "amount", "category"]].to_dict(orient="records")
