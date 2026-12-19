"""Charts saved to the images/ folder."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#1f2933"
MUTED = "#7b8794"
BLUE = "#2f6fdf"
ORANGE = "#e8833a"
GREEN = "#2e9e6b"
RED = "#d64545"

plt.rcParams.update({
    "figure.dpi": 130,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "font.size": 10,
})


def _rupees(x, _=None):
    if abs(x) >= 1000:
        return f"₹{x/1000:.1f}".rstrip("0").rstrip(".") + "k"
    return f"₹{x:.0f}"


def plot_forecast(labels, actual, fitted, split_idx, next_label, next_value, out: Path):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(labels))
    ax.plot(x, actual, "o-", color=INK, lw=1.8, ms=4, label="Actual")
    ax.plot(x[:split_idx], fitted[:split_idx], "--", color=BLUE, lw=1.6, label="Model (train)")
    ax.plot(x[split_idx - 1:], fitted[split_idx - 1:], "--", color=ORANGE, lw=1.8, label="Model (test)")
    ax.axvspan(split_idx - 0.5, len(labels) - 0.5, color=ORANGE, alpha=0.06)
    ax.plot([len(labels)], [next_value], "D", color=GREEN, ms=8, label=f"Forecast {next_label}")
    ax.annotate(_rupees(next_value), (len(labels), next_value), textcoords="offset points",
                xytext=(0, 10), ha="center", color=GREEN, fontweight="bold")
    ticks = list(x[::3]) + [len(labels)]
    ax.set_xticks(ticks, [labels[i] for i in x[::3]] + [next_label], rotation=45, ha="right")
    ax.yaxis.set_major_formatter(_rupees)
    ax.set_title("Monthly spending: actual vs linear-regression model")
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_loss(loss_history, out: Path):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(np.arange(1, len(loss_history) + 1), loss_history, color=BLUE, lw=1.8)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (log scale)")
    ax.set_title("Gradient descent: training loss")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_residuals(fitted, residuals, out: Path):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.axhline(0, color=MUTED, lw=1)
    ax.scatter(fitted, residuals, color=BLUE, s=28, alpha=0.85)
    ax.xaxis.set_major_formatter(_rupees)
    ax.yaxis.set_major_formatter(_rupees)
    ax.set_xlabel("Predicted monthly total")
    ax.set_ylabel("Actual − predicted")
    ax.set_title("Residuals (should look like random noise)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_categories(categories, last_month, forecast, last_label, next_label, out: Path):
    order = np.argsort(forecast)
    cats = [categories[i] for i in order]
    last = np.asarray(last_month)[order]
    nxt = np.asarray(forecast)[order]
    y = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(cats) + 1.4))
    ax.barh(y + 0.2, last, height=0.38, color="#c5ccd6", label=last_label)
    ax.barh(y - 0.2, nxt, height=0.38, color=BLUE, label=f"Forecast {next_label}")
    for yi, l, n in zip(y, last, nxt):
        change = (n - l) / l * 100 if l else 0
        colour = RED if change > 5 else GREEN if change < -5 else MUTED
        ax.text(max(l, n) * 1.02, yi - 0.2, f"₹{n:,.0f}  ({change:+.0f}%)",
                va="center", fontsize=9, color=colour)
    ax.set_yticks(y, cats)
    ax.xaxis.set_major_formatter(_rupees)
    ax.set_xlim(0, max(last.max(), nxt.max()) * 1.35)
    ax.set_title("Next month by category")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
