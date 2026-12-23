"""Candidate models, repeated cross-validation, conformal intervals and local explanations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import RepeatedKFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def candidates(seed: int = 0) -> dict[str, Pipeline]:
    alphas = np.logspace(-3, 3, 30)
    return {
        "baseline: BMI only (2024 version)": Pipeline([
            ("pick", ColumnTransformer([("bmi", "passthrough", ["bmi"])])), ("lr", LinearRegression())]),
        "linear regression (all features)": make_pipeline(StandardScaler(), LinearRegression()),
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)),
        "lasso": make_pipeline(StandardScaler(), LassoCV(alphas=alphas, max_iter=20000, random_state=seed)),
        "random forest": make_pipeline(RandomForestRegressor(n_estimators=400, min_samples_leaf=5, random_state=seed)),
        "gradient boosting": make_pipeline(HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, random_state=seed)),
    }


def compare(X, y, seed: int = 0, splits: int = 5, repeats: int = 5) -> pd.DataFrame:
    """Repeated k-fold CV so model differences are not just one lucky split."""
    cv = RepeatedKFold(n_splits=splits, n_repeats=repeats, random_state=seed)
    rows = []
    for name, model in candidates(seed).items():
        r = cross_validate(model, X, y, cv=cv, n_jobs=-1,
                           scoring=("neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"))
        rmse = -r["test_neg_root_mean_squared_error"]
        rows.append({"model": name, "rmse": rmse.mean(), "rmse_std": rmse.std(),
                     "mae": -r["test_neg_mean_absolute_error"].mean(), "r2": r["test_r2"].mean()})
    return pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True).round(3)


class ConformalRegressor:
    """Split-conformal prediction intervals: distribution-free, with a coverage guarantee."""

    def __init__(self, model, alpha: float = 0.1):
        self.model, self.alpha = model, alpha

    def fit(self, X_fit, y_fit, X_cal, y_cal):
        self.model.fit(X_fit, y_fit)
        resid = np.abs(np.asarray(y_cal) - self.model.predict(X_cal))
        n = len(resid)
        self.q_ = float(np.quantile(resid, min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n), method="higher"))
        return self

    def predict(self, X):
        p = self.model.predict(X)
        return p, p - self.q_, p + self.q_


def explain(model, X_background: pd.DataFrame, x: pd.DataFrame) -> pd.Series:
    """Model-agnostic local explanation: change in prediction when each feature is set to the population mean."""
    base = float(model.predict(x)[0])
    means = X_background.mean()
    contrib = {}
    for f in X_background.columns:
        x2 = x.copy()
        x2[f] = means[f]
        contrib[f] = base - float(model.predict(x2)[0])
    return pd.Series(contrib).sort_values(key=np.abs, ascending=False)
