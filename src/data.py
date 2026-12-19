"""Loading raw transactions and turning them into monthly series."""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"date", "category", "amount"}


def load_transactions(path: str) -> pd.DataFrame:
    """Read a CSV of transactions with columns: date, category, amount."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing column(s): {', '.join(sorted(missing))}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").astype(float)
    df["category"] = df["category"].astype(str).str.strip().str.title()
    df = df.dropna(subset=["date", "amount"])
    df = df[df["amount"] > 0]
    if df.empty:
        raise ValueError("No valid transactions found in the CSV.")
    return df.sort_values("date").reset_index(drop=True)


def monthly_table(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot transactions into one row per month, one column per category,
    plus a ``Total`` column. Months with no spending in a category get 0."""
    month = df["date"].dt.to_period("M")
    table = (
        df.assign(month=month)
        .pivot_table(index="month", columns="category", values="amount",
                     aggfunc="sum", fill_value=0.0)
    )
    full_range = pd.period_range(table.index.min(), table.index.max(), freq="M")
    table = table.reindex(full_range, fill_value=0.0)
    table.index.name = "month"
    table.columns.name = None
    table["Total"] = table.sum(axis=1)
    return table


def drop_partial_last_month(df: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """If the newest month in the data has only just started (last transaction
    before the 25th), it isn't a full month, so leave it out of training."""
    last = df["date"].max()
    if last.day < 25 and len(table) > 1:
        return table.iloc[:-1]
    return table


def month_features(periods: pd.PeriodIndex, start: pd.Period,
                   festive_months=(10, 11)) -> np.ndarray:
    """Build the feature matrix for a list of months.

    * t            - months since the first month (captures the trend)
    * sin, cos     - month of year on a circle (captures yearly seasonality)
    * festive      - 1 in festival months (Diwali season by default), else 0
    """
    t = np.array([(p - start).n for p in periods], dtype=float)
    m = np.array([p.month for p in periods], dtype=float)
    angle = 2 * np.pi * (m - 1) / 12
    festive = np.isin(m, festive_months).astype(float)
    return np.column_stack([t, np.sin(angle), np.cos(angle), festive])


FEATURE_NAMES = ["trend (per month)", "season sin", "season cos", "festive month"]
