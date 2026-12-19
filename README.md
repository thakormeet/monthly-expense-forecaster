# 💸 Monthly Expense Forecaster

Predict **next month's spending**, overall and per category, from your own transaction history using **linear regression**, implemented **from scratch in NumPy** (gradient descent and the normal equation) and checked against **scikit-learn**.

![Forecast](images/forecast.png)

## What it does

1. Reads a CSV of transactions: `date, category, amount`
2. Rolls them up into monthly totals per category (empty months count as ₹0)
3. Learns trend + yearly seasonality + festival-month effect with linear regression
4. Tests honestly on the **latest months it has never seen** (time-based split, no shuffling)
5. Forecasts next month for every category and shows which one is rising fastest

```text
Test-set accuracy on monthly TOTAL
  Model                             R²         MAE        RMSE
  Scratch: gradient descent      0.527      ₹3,579      ₹4,148
  Scratch: normal equation       0.527      ₹3,579      ₹4,148
  scikit-learn                   0.527      ₹3,579      ₹4,148
  Baseline: avg of last 3       -0.048      ₹5,480      ₹6,176

Forecast for Jan 2027  (model refit on all 24 months)
  Category            Dec 2026    Jan 2027   Change   Trend/mo
  Food                 ₹14,104     ₹13,570      -4%       +128
  Rent                 ₹12,960     ₹13,472      +4%        +72
  ...
  Total                ₹36,166     ₹36,160      -0%       +201

Fastest-rising category: Food (about ₹128 more each month)
```

The from-scratch model matches scikit-learn exactly, and it beats the "average of the last 3 months" baseline by about ₹1,900 MAE.

## Quick start

```bash
git clone https://github.com/thakormeet/monthly-expense-forecaster.git
cd monthly-expense-forecaster
pip install -r requirements.txt

python forecast.py                   # runs on the bundled sample data
python forecast.py my_expenses.csv   # your own data
python -m pytest -q                  # 8 tests
```

Options: `--test-months 4` (hold-out size), `--l2 1.0` (ridge penalty, useful with less than a year of data), `--no-plots`.

### Your CSV format

```csv
date,category,amount
2026-11-01,Rent,12960
2026-11-03,Food,420
2026-11-03,Transport,95
```

Any categories work. Headers are case-insensitive, bad rows are skipped, and a month that has only just started is left out of training. You need at least 8 full months. Files named `my_expenses*.csv` are git-ignored so your real data stays private.

## The model

For each month *t* the features are:

| Feature | Meaning |
|---|---|
| `t` | months since the start: the **trend** (₹ change per month) |
| `sin(2π·m/12)`, `cos(2π·m/12)` | month of year on a circle: smooth **seasonality** (e.g. summer AC bills) |
| `festive` | 1 in Oct/Nov: the **Diwali shopping** bump |

$$\hat y = w_1 t + w_2 \sin\tfrac{2\pi m}{12} + w_3 \cos\tfrac{2\pi m}{12} + w_4\,\text{festive} + b$$

Minimising mean squared error $J(w,b)=\frac1n\sum(\hat y_i-y_i)^2$ two ways:

- **Normal equation:** $\theta = (A^\top A + \lambda I)^{-1}A^\top y$, an exact solution in one step
- **Gradient descent:** $w \leftarrow w - \alpha\,\frac{2}{n}X^\top(\hat y - y)$, with features standardised first so it converges in about 240 epochs

Weights are converted back to the original scale afterwards, so `coef_` reads in plain rupees: on the sample data, festival months add **≈ ₹10,450** and spending grows **≈ ₹325/month**.

| Gradient descent loss | Residuals |
|---|---|
| ![Loss](images/loss_curve.png) | ![Residuals](images/residuals.png) |

![Categories](images/categories.png)

## Project structure

```text
monthly-expense-forecaster/
├── forecast.py              # CLI: compare models, forecast, save charts
├── src/
│   ├── linear_regression.py # from-scratch model (GD + normal equation + L2)
│   ├── data.py              # CSV loading, monthly pivot, feature building
│   ├── metrics.py           # R², MAE, RMSE by hand
│   └── plots.py             # matplotlib charts
├── data/
│   ├── generate_sample.py   # makes the realistic sample dataset
│   └── sample_expenses.csv  # 2 years, ~1,100 transactions (made up)
├── tests/test_model.py      # checks scratch model & metrics vs scikit-learn
└── images/                  # generated charts
```

## Limitations and next steps

- Linear regression can't see **step changes** coming (e.g. a rent hike in January). It spreads them out as a gentle trend.
- Only about 24 data points, so the model stays small on purpose (4 features). More features would overfit.
- Ideas: a prediction interval from residual spread, a "will I overspend?" **logistic regression** classifier, or a small web UI.

## Sample data

`data/sample_expenses.csv` is synthetic (seeded, reproducible), not anyone's real spending. It models about 7% yearly inflation, an 8% yearly rent hike, higher electricity in Apr to Jun, and a shopping spike in Oct/Nov.
