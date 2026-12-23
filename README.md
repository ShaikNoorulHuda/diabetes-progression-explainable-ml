# Diabetes Progression: Explainable ML with Calibrated Uncertainty

Predicts how far a patient's diabetes will progress in one year from 10 routine baseline measurements.
Most importantly, it says **how sure it is** (a 90% prediction interval with a statistical coverage
guarantee) and **why** (the main drivers for each patient). Models are compared with repeated
cross-validation, not one lucky split, and everything is summarised in an auto-generated model card.
It is served through a FastAPI endpoint.

This replaces my 2024 notebook, which fitted a straight line on BMI alone (R² 0.23). Healthcare and
other regulated settings now expect uncertainty, explanations and documented model choice, not just
a single score.

## Architecture

```mermaid
flowchart LR
    D[("Diabetes cohort<br/>442 patients · 10 features")] --> CV["Repeated 5×5 CV<br/>6 candidate models"]
    CV --> S["Model choice<br/>simplest within 1 SD of best"]
    S --> C["Split-conformal calibration<br/>90% intervals"]
    C --> E["Explanations<br/>permutation importance · per-patient drivers"]
    E --> MC["Model card"]
    C --> API["FastAPI /predict<br/>prediction · interval · top drivers"]
    style C fill:#0b5d63,color:#fff,stroke:#08454a
```

## Results

**Model comparison** (5 × repeated 5-fold CV, 25 fits each):

| Model | RMSE | R² |
|---|---|---|
| **Linear regression, all features** (chosen) | **54.6 ± 3.9** | **0.49** |
| Ridge | 54.7 ± 3.8 | 0.49 |
| Lasso | 54.7 ± 3.7 | 0.49 |
| Random forest | 56.9 ± 3.9 | 0.45 |
| Gradient boosting | 58.4 ± 4.0 | 0.42 |
| BMI only (the 2024 version) | 62.5 ± 3.2 | 0.33 |

On 442 patients, **simple linear models beat random forests and gradient boosting**. The model
choice rule prefers the most explainable model that is statistically tied with the best.

**Uncertainty.** On held-out patients: RMSE 58.2, and the 90% conformal interval
(prediction ± 93.9) covered **89%** of true outcomes, matching its 90% target. The interval is wide,
and the model card says so: this data supports population insight, not confident individual
prognosis.

**Main drivers** (permutation importance): log triglycerides, blood pressure, total cholesterol, BMI.

Real API answer for a 50-year-old with BMI 32:

```json
{"prediction": 231.2, "interval": {"level": 0.9, "low": 137.3, "high": 325.1},
 "top_drivers": [{"feature": "Body mass index", "effect": 29.7},
                 {"feature": "Total cholesterol (tc)", "effect": 22.2},
                 {"feature": "Log triglycerides (ltg)", "effect": 18.1},
                 {"feature": "Mean blood pressure", "effect": 10.0}],
 "model": "linear regression (all features)", "disclaimer": "Research model, not for clinical use."}
```

## Tools and technology

| Area | Technology |
|---|---|
| Modelling | scikit-learn pipelines: LinearRegression, RidgeCV, LassoCV, RandomForest, HistGradientBoosting |
| Validation | `RepeatedKFold` (5×5), RMSE / MAE / R² with spread, one-standard-error-style model choice |
| Uncertainty | Split-conformal prediction intervals (distribution-free coverage guarantee) |
| Explainability | Permutation importance (global), occlusion-style per-patient contributions (model-agnostic) |
| Serving | FastAPI + Pydantic v2 with clinical-range validation |
| Governance | Auto-generated model card with intended use, limitations and disclaimer |
| Testing | pytest: data units, all-features beats BMI-only, conformal coverage, explanation correctness, API |

## Run

```bash
pip install -r requirements.txt
python -m diabetes_ml.train          # CV comparison, calibration, artifacts/model_card.md
uvicorn diabetes_ml.api:app          # POST /predict
pytest
```

Data: Efron, Hastie, Johnstone & Tibshirani (2004), *Least Angle Regression*, bundled with scikit-learn.

## Author

**Noorulhuda Shaik**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/nooruls) · [GitHub](https://github.com/ShaikNoorulHuda)
