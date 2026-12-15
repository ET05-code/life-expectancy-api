"""Train the chosen model on all the data and save it for the API to use."""

import joblib
import pandas as pd
import sklearn

from clean import FEATURE_COLUMNS, TARGET
from predictor import MODEL_PATH, predict
from train import CLEAN_DATA, country_splits, evaluate, make_linear_model


def build_bundle(data):
    """Fit the chosen model on every row and describe how good it is."""
    honest = evaluate(make_linear_model(), data, country_splits(data))
    model = make_linear_model()
    model.fit(data[FEATURE_COLUMNS], data[TARGET])
    return {
        "model": model,
        "features": list(FEATURE_COLUMNS),
        "typical_error_years": round(float(honest["mae"]), 2),
        "r2_new_countries": round(float(honest["r2"]), 2),
        "trained_on_rows": len(data),
        "trained_on_countries": int(data["country_code"].nunique()),
        "years": [int(data["year"].min()), int(data["year"].max())],
        "sklearn_version": sklearn.__version__,
    }


def save_bundle(bundle, path=MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


if __name__ == "__main__":
    bundle = build_bundle(pd.read_csv(CLEAN_DATA))
    save_bundle(bundle)
    print(f"Saved {MODEL_PATH}")
    for name in ("typical_error_years", "r2_new_countries", "trained_on_rows", "trained_on_countries", "years"):
        print(f"  {name}: {bundle[name]}")
    print()
    examples = {
        "lower income": dict(gdp_per_capita=800, internet_users=10, urban_population=30, health_spending=4, fertility_rate=5.0),
        "middle income": dict(gdp_per_capita=6000, internet_users=60, urban_population=60, health_spending=5, fertility_rate=2.5),
        "high income": dict(gdp_per_capita=45000, internet_users=90, urban_population=85, health_spending=10, fertility_rate=1.6),
    }
    print("Example predictions (years):")
    for label, inputs in examples.items():
        print(f"  {label:14} {predict(bundle, inputs):.1f}")