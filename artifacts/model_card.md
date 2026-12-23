# Model card: diabetes progression v2.0.0

**Task.** Predict a quantitative measure of diabetes progression one year after baseline (range ~25-346)
from 10 baseline measurements. Research and teaching use only, **not a clinical decision tool**.

**Data.** Efron et al. (2004), 442 patients, bundled with scikit-learn.

## Model comparison (5 x repeated 5-fold CV)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| linear regression (all features) | 54.564 ± 3.888 | 44.318 | 0.491 |
| ridge | 54.668 ± 3.794 | 44.459 | 0.489 |
| lasso | 54.678 ± 3.745 | 44.503 | 0.489 |
| random forest | 56.915 ± 3.909 | 46.253 | 0.446 |
| gradient boosting | 58.436 ± 3.973 | 46.671 | 0.415 |
| baseline: BMI only (2024 version) | 62.471 ± 3.242 | 51.947 | 0.334 |

**Chosen:** linear regression (all features) (the simplest model within one standard deviation of the best RMSE).

## Held-out test

RMSE 58.17. 90% split-conformal interval: prediction ± 93.9,
observed coverage 89% on unseen patients.

## What drives predictions (permutation importance on test, R² drop)

| Feature | Importance |
|---|---|
| Log triglycerides (ltg) | 0.259 |
| Mean blood pressure | 0.162 |
| Total cholesterol (tc) | 0.144 |
| Body mass index | 0.092 |
| Cholesterol/HDL ratio | 0.058 |

**Limitations.** Small single-cohort dataset from the early 2000s; wide intervals mean individual
predictions are uncertain; sex is coded 1/2 without documentation; no external validation.
