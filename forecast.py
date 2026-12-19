"""Monthly Expense Forecaster - predict next month's spending with linear regression.

Usage:
    python forecast.py                          # uses data/sample_expenses.csv
    python forecast.py my_expenses.csv          # your own CSV (date,category,amount)
    python forecast.py my.csv --test-months 4 --l2 1.0 --no-plots
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge

from src.data import (FEATURE_NAMES, drop_partial_last_month, load_transactions,
                      month_features, monthly_table)
from src.linear_regression import LinearRegressionScratch
from src.metrics import report
from src import plots

ROOT = Path(__file__).resolve().parent
MIN_MONTHS = 8


def inr(x: float) -> str:
    return f"₹{x:,.0f}"


def parse_args():
    p = argparse.ArgumentParser(description="Forecast next month's expenses.")
    p.add_argument("csv", nargs="?", default=str(ROOT / "data" / "sample_expenses.csv"),
                   help="CSV with columns date, category, amount")
    p.add_argument("--test-months", type=int, default=6,
                   help="how many of the latest months to hold out for testing (default 6)")
    p.add_argument("--l2", type=float, default=0.0,
                   help="ridge (L2) penalty; try 1.0 if you have few months of data")
    p.add_argument("--no-plots", action="store_true", help="skip saving charts")
    p.add_argument("--out", default=str(ROOT / "images"), help="folder for charts")
    return p.parse_args()


def main():
    args = parse_args()
    tx = load_transactions(args.csv)
    table = drop_partial_last_month(tx, monthly_table(tx))
    n = len(table)
    if n < MIN_MONTHS:
        raise SystemExit(f"Need at least {MIN_MONTHS} full months of data, found {n}.")

    test_months = min(args.test_months, n // 3)
    periods = table.index
    start = periods[0]
    X = month_features(periods, start)
    next_period = periods[-1] + 1
    X_next = month_features([next_period], start)
    labels = [p.strftime("%b %Y") for p in periods]
    next_label = next_period.strftime("%b %Y")

    print(f"\nLoaded {len(tx):,} transactions -> {n} full months "
          f"({labels[0]} to {labels[-1]})")
    print(f"Train on first {n - test_months} months, test on last {test_months}.\n")

    # ---------------------------------------------------------------- 1. compare models
    y = table["Total"].to_numpy()
    split = n - test_months
    X_tr, X_te, y_tr, y_te = X[:split], X[split:], y[:split], y[split:]

    sk = Ridge(alpha=args.l2) if args.l2 > 0 else LinearRegression()
    models = {
        "Scratch: gradient descent": LinearRegressionScratch("gd", l2=args.l2),
        "Scratch: normal equation": LinearRegressionScratch("normal", l2=args.l2),
        "scikit-learn": sk,
    }
    print("Test-set accuracy on monthly TOTAL")
    print(f"  {'Model':<28}{'R²':>8}{'MAE':>12}{'RMSE':>12}")
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        m = report(y_te, model.predict(X_te))
        print(f"  {name:<28}{m['R2']:>8.3f}{inr(m['MAE']):>12}{inr(m['RMSE']):>12}")
    naive = report(y_te, np.full_like(y_te, y_tr[-3:].mean()))
    print(f"  {'Baseline: avg of last 3':<28}{naive['R2']:>8.3f}"
          f"{inr(naive['MAE']):>12}{inr(naive['RMSE']):>12}")

    gd = models["Scratch: gradient descent"]
    diff = np.max(np.abs(gd.predict(X_te) - sk.predict(X_te)))
    print(f"\n  Max difference, scratch GD vs scikit-learn: {inr(diff)} "
          f"(GD stopped after {len(gd.loss_history_)} epochs)")

    print("\nWhat the model learned (total spend):")
    for fname, w in zip(FEATURE_NAMES, gd.coef_):
        print(f"  {fname:<20}{w:>+12,.0f}")

    # ------------------------------------------------- 2. refit on all data, forecast
    print(f"\nForecast for {next_label}  (model refit on all {n} months)")
    print(f"  {'Category':<16}{labels[-1]:>12}{next_label:>12}{'Change':>9}{'Trend/mo':>11}")
    cats = [c for c in table.columns if c != "Total"]
    rows = []
    for col in cats + ["Total"]:
        yc = table[col].to_numpy()
        model = LinearRegressionScratch("normal", l2=args.l2).fit(X, yc)
        pred = max(0.0, float(model.predict(X_next)[0]))
        rows.append((col, yc[-1], pred, model.coef_[0]))
    cat_rows = rows[:-1]
    cat_sum = sum(r[2] for r in cat_rows)
    for col, last, pred, trend in sorted(cat_rows, key=lambda r: -r[2]) + [rows[-1]]:
        if col == "Total":
            print("  " + "-" * 58)
        change = (pred - last) / last * 100 if last else 0
        print(f"  {col:<16}{inr(last):>12}{inr(pred):>12}{change:>+8.0f}%{trend:>+11,.0f}")
    print(f"  (sum of category forecasts: {inr(cat_sum)})")

    rising = max(cat_rows, key=lambda r: r[3])
    print(f"\nFastest-rising category: {rising[0]} (about {inr(rising[3])} more each month)")

    # --------------------------------------------------------------------- 3. charts
    if not args.no_plots:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        final_total = LinearRegressionScratch("normal", l2=args.l2).fit(X_tr, y_tr)
        fitted = final_total.predict(X)
        plots.plot_forecast(labels, y, fitted, split, next_label, rows[-1][2],
                            out / "forecast.png")
        plots.plot_loss(gd.loss_history_, out / "loss_curve.png")
        plots.plot_residuals(fitted[:split], y_tr - fitted[:split], out / "residuals.png")
        plots.plot_categories([r[0] for r in cat_rows], [r[1] for r in cat_rows],
                              [r[2] for r in cat_rows], labels[-1], next_label,
                              out / "categories.png")
        print(f"\nCharts saved to {out}/")


if __name__ == "__main__":
    main()
