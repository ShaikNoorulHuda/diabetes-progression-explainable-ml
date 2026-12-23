# Diabetes Progression: Linear Regression Baseline

Predicts one-year diabetes disease progression from body mass index with simple linear
regression, then measures how much of the variation a single feature can explain.
A small, honest baseline: it shows why one feature is not enough and what to try next.

## Approach

```mermaid
flowchart LR
    D["Diabetes dataset<br/>442 patients · 10 features"] --> E["EDA<br/>describe · correlation heatmap · nulls"]
    E --> F["Feature: BMI only"]
    F --> S["80/20 split<br/>random_state=42"]
    S --> M["LinearRegression"]
    M --> R["Evaluate<br/>MSE · RMSE · R²"]
    style M fill:#0b5d63,color:#fff,stroke:#08454a
```

## Results (test set, 89 patients)

| Metric | Value |
|---|---|
| Coefficient (per BMI unit) | 10.76 |
| Intercept | -131.87 |
| Mean squared error | 4061.83 |
| Root mean squared error | 63.73 |
| R² (variance explained) | 0.23 |

BMI alone explains about 23% of the variation in disease progression. A clear next step
is multiple regression on all ten features (age, sex, blood pressure, six serum measures)
with regularisation (Ridge or Lasso).

## Tools and technology

| Area | Technology |
|---|---|
| Language | Python, Jupyter Notebook |
| Data | pandas (dataset loaded from NC State's public copy of the Efron et al. diabetes data) |
| Modelling | scikit-learn `LinearRegression`, `train_test_split`, `mean_squared_error`, `r2_score` |
| Visualisation | matplotlib, seaborn |

## Run

```bash
pip install -r requirements.txt
jupyter notebook Linear_Regression.ipynb
```

## Author

**Noorulhuda Shaik**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/nooruls) · [GitHub](https://github.com/ShaikNoorulHuda)
