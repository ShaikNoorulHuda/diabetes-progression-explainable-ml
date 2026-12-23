from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_diabetes

FEATURES = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"]
LABELS = {"age": "Age (years)", "sex": "Sex (1/2)", "bmi": "Body mass index", "bp": "Mean blood pressure",
          "s1": "Total cholesterol (tc)", "s2": "LDL", "s3": "HDL", "s4": "Cholesterol/HDL ratio",
          "s5": "Log triglycerides (ltg)", "s6": "Blood sugar (glu)"}


def load() -> tuple[pd.DataFrame, pd.Series]:
    """442 patients, 10 baseline measurements, target = disease progression one year later.

    Shipped with scikit-learn (Efron et al., 2004), so no download is needed. Unscaled, real units.
    """
    d = load_diabetes(as_frame=True, scaled=False)
    return d.data[FEATURES], d.target.rename("progression")
