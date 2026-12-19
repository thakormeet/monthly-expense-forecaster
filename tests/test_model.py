import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_transactions, month_features, monthly_table  # noqa: E402
from src.linear_regression import LinearRegressionScratch  # noqa: E402
from src.metrics import mae, r2, rmse  # noqa: E402


@pytest.fixture
def xy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3)) * [1, 10, 100]
    y = X @ np.array([3.0, -0.5, 0.02]) + 7 + rng.normal(0, 0.1, 200)
    return X, y


@pytest.mark.parametrize("method", ["gd", "normal"])
def test_matches_sklearn(xy, method):
    X, y = xy
    ours = LinearRegressionScratch(method).fit(X, y)
    ref = LinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, rtol=1e-4, atol=1e-6)
    assert ours.intercept_ == pytest.approx(ref.intercept_, rel=1e-4)


def test_gd_loss_decreases(xy):
    X, y = xy
    model = LinearRegressionScratch("gd").fit(X, y)
    loss = model.loss_history_
    assert loss[-1] < loss[0]
    assert all(b <= a + 1e-9 for a, b in zip(loss, loss[1:]))


def test_ridge_matches_sklearn_on_standardised_data(xy):
    X, y = xy
    Xs = (X - X.mean(0)) / X.std(0)
    ours = LinearRegressionScratch("normal", l2=5.0).fit(Xs, y)
    ref = Ridge(alpha=5.0).fit(Xs, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, rtol=1e-6)


def test_metrics_match_sklearn():
    y = np.array([3.0, 5, 2, 8, 7])
    p = np.array([2.5, 5.5, 2, 7, 8])
    assert mae(y, p) == pytest.approx(mean_absolute_error(y, p))
    assert rmse(y, p) == pytest.approx(np.sqrt(mean_squared_error(y, p)))
    assert r2(y, p) == pytest.approx(r2_score(y, p))


def test_monthly_table_fills_gaps(tmp_path):
    csv = tmp_path / "t.csv"
    pd.DataFrame({
        "Date": ["2026-01-03", "2026-01-20", "2026-03-02"],
        "Category": ["food", "Rent ", "food"],
        "Amount": [100, 500, 50],
    }).to_csv(csv, index=False)
    table = monthly_table(load_transactions(csv))
    assert list(table.index.astype(str)) == ["2026-01", "2026-02", "2026-03"]
    assert table.loc["2026-02", "Total"] == 0
    assert table.loc["2026-01", "Total"] == 600
    assert set(table.columns) == {"Food", "Rent", "Total"}


def test_month_features_shape():
    periods = pd.period_range("2025-01", periods=14, freq="M")
    X = month_features(periods, periods[0])
    assert X.shape == (14, 4)
    assert X[0, 0] == 0 and X[13, 0] == 13
    assert X[9, 3] == 1 and X[0, 3] == 0  # October is festive


def test_cli_runs():
    out = subprocess.run([sys.executable, str(ROOT / "forecast.py"), "--no-plots"],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "Forecast for" in out.stdout
