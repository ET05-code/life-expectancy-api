"""Load the saved model and turn one set of numbers into a prediction."""

import math
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path("model/life_expectancy_model.joblib")


def load_bundle(path=MODEL_PATH):
    return joblib.load(path)


def predict(bundle, inputs):
    """Predict life expectancy in years from a dict of the five indicators."""
    expected = bundle["features"]
    missing = [name for name in expected if name not in inputs]
    unknown = [name for name in inputs if name not in expected]
    if missing:
        raise ValueError(f"Missing values for: {', '.join(missing)}")
    if unknown:
        raise ValueError(f"Unknown inputs: {', '.join(unknown)}")
    for name in expected:
        if not math.isfinite(inputs[name]):
            raise ValueError(f"{name} must be a real number")
    if inputs["gdp_per_capita"] <= 0:
        raise ValueError("gdp_per_capita must be above 0")
    row = pd.DataFrame([{name: inputs[name] for name in expected}])
    return float(bundle["model"].predict(row)[0])