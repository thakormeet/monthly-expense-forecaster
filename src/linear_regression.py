"""Linear regression implemented from scratch with NumPy.

Two ways to fit the same model  y_hat = X @ w + b :

* ``method="normal"``  - closed-form normal equation  w = (XᵀX + λI)⁻¹ Xᵀy
* ``method="gd"``      - batch gradient descent on the mean squared error

Features are standardised internally (zero mean, unit variance) so gradient
descent converges quickly and the learned weights are comparable in size.
Weights are converted back to the original feature scale after fitting, so
``coef_`` and ``intercept_`` mean the same thing as in scikit-learn.
"""

from __future__ import annotations

import numpy as np


class LinearRegressionScratch:
    def __init__(
        self,
        method: str = "gd",
        learning_rate: float = 0.05,
        epochs: int = 5000,
        l2: float = 0.0,
        tol: float = 1e-10,
    ):
        if method not in {"gd", "normal"}:
            raise ValueError("method must be 'gd' or 'normal'")
        self.method = method
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.tol = tol
        self.loss_history_: list[float] = []

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        self._mu = X.mean(axis=0)
        self._sigma = X.std(axis=0)
        self._sigma[self._sigma == 0] = 1.0  # constant columns
        Xs = (X - self._mu) / self._sigma

        if self.method == "normal":
            w, b = self._fit_normal(Xs, y)
        else:
            w, b = self._fit_gd(Xs, y)

        # back to original scale:  y = (X-mu)/sigma @ w + b
        self.coef_ = w / self._sigma
        self.intercept_ = b - np.sum(self._mu * self.coef_)
        return self

    def _fit_normal(self, Xs, y):
        n, d = Xs.shape
        A = np.hstack([np.ones((n, 1)), Xs])      # bias column
        reg = self.l2 * np.eye(d + 1)
        reg[0, 0] = 0.0                            # don't penalise the bias
        theta = np.linalg.solve(A.T @ A + reg, A.T @ y)
        self.loss_history_ = [self._mse(A @ theta, y)]
        return theta[1:], theta[0]

    def _fit_gd(self, Xs, y):
        n, d = Xs.shape
        w = np.zeros(d)
        b = float(y.mean())                        # good starting point
        self.loss_history_ = []
        prev = np.inf
        for _ in range(self.epochs):
            err = Xs @ w + b - y
            loss = self._mse(Xs @ w + b, y) + self.l2 * np.sum(w**2) / n
            self.loss_history_.append(loss)
            grad_w = (2 / n) * (Xs.T @ err) + (2 * self.l2 / n) * w
            grad_b = (2 / n) * err.sum()
            w -= self.learning_rate * grad_w
            b -= self.learning_rate * grad_b
            if abs(prev - loss) < self.tol * max(1.0, prev):
                break
            prev = loss
        return w, b

    # -------------------------------------------------------------- predict
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X @ self.coef_ + self.intercept_

    @staticmethod
    def _mse(y_hat, y):
        return float(np.mean((y_hat - y) ** 2))
