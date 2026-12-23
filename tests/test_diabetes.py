import importlib

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression

from diabetes_ml.data import load
from diabetes_ml.models import ConformalRegressor, compare, explain

PATIENT = {"age": 50, "sex": 1, "bmi": 32.0, "bp": 101, "s1": 157, "s2": 93, "s3": 38, "s4": 4, "s5": 4.9, "s6": 87}


def test_data_is_real_units():
    X, y = load()
    assert X.shape == (442, 10) and 18 <= X.bmi.min() < X.bmi.max() <= 45


def test_all_features_beat_bmi_only():
    X, y = load()
    t = compare(X, y, splits=5, repeats=1).set_index("model")
    assert t.loc["ridge", "rmse"] < t.loc["baseline: BMI only (2024 version)", "rmse"]


def test_conformal_coverage_close_to_target():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=4000)})
    y = 3 * X.a + rng.normal(size=4000)
    c = ConformalRegressor(LinearRegression(), alpha=0.1).fit(X[:1000], y[:1000], X[1000:2000], y[1000:2000])
    _, lo, hi = c.predict(X[2000:])
    cover = np.mean((y[2000:] >= lo) & (y[2000:] <= hi))
    assert 0.87 <= cover <= 0.93


def test_explanation_identifies_the_driver():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    m = LinearRegression().fit(X, 5 * X.a + 0.1 * X.b)
    e = explain(m, X, pd.DataFrame({"a": [2.0], "b": [2.0]}))
    assert e.index[0] == "a" and abs(e["a"] - 10) < 0.5


def test_api_predicts_with_interval(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from diabetes_ml import train
    train.main()
    import diabetes_ml.api as api
    importlib.reload(api)
    c = TestClient(api.app)
    r = c.post("/predict", json=PATIENT).json()
    assert r["interval"]["low"] < r["prediction"] < r["interval"]["high"] and len(r["top_drivers"]) == 4
    assert c.post("/predict", json={**PATIENT, "bmi": 90}).status_code == 422
