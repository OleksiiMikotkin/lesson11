"""Quick pandas analysis of transactions.csv for verifying golden set facts."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CSV_PATH = Path(__file__).parent / "transactions.csv"


def load() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH, parse_dates=["date"])
    return df


def coffee_september_2025(df: pd.DataFrame) -> float:
    mask = (
        (df["category"] == "coffee")
        & (df["date"].dt.year == 2025)
        & (df["date"].dt.month == 9)
        & (df["amount"] < 0)
    )
    total = df.loc[mask, "amount"].sum()
    return round(abs(total), 2)

def coffee_april_2026(df: pd.DataFrame) -> float:
    mask = (
        (df["category"] == "coffee")
        & (df["date"].dt.year == 2026)
        & (df["date"].dt.month == 4)
        & (df["amount"] < 0)
    )
    total = df.loc[mask, "amount"].sum()
    return round(abs(total), 2)


def groceries_october_2025(df: pd.DataFrame) -> float:
    mask = (
        (df["category"] == "groceries")
        & (df["date"].dt.year == 2025)
        & (df["date"].dt.month == 10)
        & (df["amount"] < 0)
    )
    total = df.loc[mask, "amount"].sum()
    return round(abs(total), 2)


if __name__ == "__main__":
    df = load()
    print(f"Coffee — April 2026:  ${coffee_april_2026(df)}")
    #print(f"Coffee — September 2025:  ${coffee_september_2025(df)}")
    print(f"Groceries — October 2025: ${groceries_october_2025(df)}")
