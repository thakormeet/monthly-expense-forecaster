"""Generate a realistic sample of personal transactions (in ₹) for 2 years.

Run:  python data/generate_sample.py
Writes data/sample_expenses.csv. The numbers are made up but follow patterns
real budgets have: slow inflation, a yearly rent hike, higher electricity in
summer, and a shopping spike in the Diwali months.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
start, end = "2025-01-01", "2026-12-31"
days = pd.date_range(start, end, freq="D")
rows = []

for d in days:
    months_in = (d.year - 2025) * 12 + d.month - 1
    inflation = 1 + 0.006 * months_in  # ~7% a year

    # Rent: paid on the 1st, 8% hike every January after the first year
    if d.day == 1:
        rent = 12000 * (1.08 ** (d.year - 2025))
        rows.append((d, "Rent", round(rent)))

    # Bills: electricity + phone + internet on the 5th; AC months cost more
    if d.day == 5:
        summer = 1.6 if d.month in (4, 5, 6) else 1.0
        bill = (1400 * summer + 999) * inflation * rng.normal(1, 0.05)
        rows.append((d, "Bills", round(bill)))

    # Food: groceries twice a week + eating out a few times a week
    if d.dayofweek in (2, 6):
        rows.append((d, "Food", round(900 * inflation * rng.normal(1, 0.15))))
    if rng.random() < 0.35:
        rows.append((d, "Food", round(350 * inflation * rng.gamma(2, 0.5))))

    # Transport: most working days
    if d.dayofweek < 5 and rng.random() < 0.8:
        rows.append((d, "Transport", round(120 * inflation * rng.normal(1, 0.25))))

    # Entertainment: weekends
    if d.dayofweek >= 5 and rng.random() < 0.5:
        rows.append((d, "Entertainment", round(450 * rng.gamma(2, 0.5))))

    # Shopping: occasional, with a big Diwali bump in Oct/Nov
    p = 0.25 if d.month in (10, 11) else 0.07
    if rng.random() < p:
        rows.append((d, "Shopping", round(1500 * inflation * rng.gamma(2, 0.5))))

    # Health: rare pharmacy / doctor visits
    if rng.random() < 0.04:
        rows.append((d, "Health", round(600 * rng.gamma(2, 0.5))))

df = pd.DataFrame(rows, columns=["date", "category", "amount"])
df["amount"] = df["amount"].clip(lower=10)
out = Path(__file__).with_name("sample_expenses.csv")
df.to_csv(out, index=False, date_format="%Y-%m-%d")
print(f"Wrote {len(df)} transactions to {out}")
