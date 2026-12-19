"""Regression metrics written out by hand (checked against scikit-learn in tests)."""

import numpy as np


def mae(y, y_hat):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(y_hat))))


def rmse(y, y_hat):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(y_hat)) ** 2)))


def r2(y, y_hat):
    y, y_hat = np.asarray(y, float), np.asarray(y_hat, float)
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def report(y, y_hat):
    return {"R2": r2(y, y_hat), "MAE": mae(y, y_hat), "RMSE": rmse(y, y_hat)}
