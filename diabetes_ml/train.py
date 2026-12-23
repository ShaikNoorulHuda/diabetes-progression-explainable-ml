"""Compare models with repeated CV, fit the chosen one with 90% conformal intervals, write a model card.

    python -m diabetes_ml.train
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from . import __version__
from .data import LABELS, load
from .models import ConformalRegressor, candidates, compare

OUT = Path("artifacts")


def choose(table) -> str:
    """Prefer the simplest (linear) model whose RMSE is within one std of the best: easier to explain to clinicians."""
    best = table.iloc[0]
    linear = table[table.model.isin(["ridge", "lasso", "linear regression (all features)"])]
    ok = linear[linear.rmse <= best.rmse + best.rmse_std]
    return ok.iloc[0].model if len(ok) else best.model


def main(seed: int = 0) -> dict:
    X, y = load()
    table = compare(X, y, seed)
    name = choose(table)

    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=seed)
    conf = ConformalRegressor(candidates(seed)[name], alpha=0.10).fit(X_fit, y_fit, X_cal, y_cal)
    pred, lo, hi = conf.predict(X_test)
    coverage = float(np.mean((y_test >= lo) & (y_test <= hi)))
    rmse = float(np.sqrt(np.mean((y_test - pred) ** 2)))

    imp = permutation_importance(conf.model, X_test, y_test, n_repeats=20, random_state=seed)
    importance = dict(sorted(zip(X.columns, imp.importances_mean.round(3)), key=lambda t: -t[1]))

    OUT.mkdir(exist_ok=True)
    joblib.dump({"model": conf.model, "q": conf.q_, "alpha": conf.alpha, "background": X_fit,
                 "name": name, "version": __version__}, OUT / "model.joblib")
    result = {"cv_comparison": table.to_dict("records"), "chosen_model": name,
              "test_rmse": round(rmse, 2), "interval_90_halfwidth": round(conf.q_, 1),
              "interval_90_test_coverage": round(coverage, 3), "permutation_importance": importance}
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    (OUT / "model_card.md").write_text(card(result), encoding="utf-8")
    return result


def card(r: dict) -> str:
    rows = "\n".join(f"| {m['model']} | {m['rmse']} ± {m['rmse_std']} | {m['mae']} | {m['r2']} |"
                     for m in r["cv_comparison"])
    imp = "\n".join(f"| {LABELS[k]} | {v} |" for k, v in list(r["permutation_importance"].items())[:5])
    return f"""# Model card: diabetes progression v{__version__}

**Task.** Predict a quantitative measure of diabetes progression one year after baseline (range ~25-346)
from 10 baseline measurements. Research and teaching use only, **not a clinical decision tool**.

**Data.** Efron et al. (2004), 442 patients, bundled with scikit-learn.

## Model comparison (5 x repeated 5-fold CV)

| Model | RMSE | MAE | R² |
|---|---|---|---|
{rows}

**Chosen:** {r['chosen_model']} (the simplest model within one standard deviation of the best RMSE).

## Held-out test

RMSE {r['test_rmse']}. 90% split-conformal interval: prediction ± {r['interval_90_halfwidth']},
observed coverage {r['interval_90_test_coverage']:.0%} on unseen patients.

## What drives predictions (permutation importance on test, R² drop)

| Feature | Importance |
|---|---|
{imp}

**Limitations.** Small single-cohort dataset from the early 2000s; wide intervals mean individual
predictions are uncertain; sex is coded 1/2 without documentation; no external validation.
"""


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, default=float))
