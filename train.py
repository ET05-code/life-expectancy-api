"""Train models and judge them honestly: how well do they predict new countries?"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from clean import FEATURE_COLUMNS, TARGET

CLEAN_DATA = Path("data/clean.csv")
FOLDS = 5


def make_linear_model():
    """Straight-line model. GDP is very skewed, so it gets a log first."""
    log_gdp = ColumnTransformer(
        [("log_gdp", FunctionTransformer(np.log), ["gdp_per_capita"])],
        remainder="passthrough",
    )
    return make_pipeline(log_gdp, LinearRegression())


def make_models():
    return {
        "Baseline: always the average": DummyRegressor(strategy="mean"),
        "Linear regression": make_linear_model(),
        "Gradient boosting": HistGradientBoostingRegressor(random_state=0),
        "Gradient boosting, simpler": HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.05,
            max_iter=200,
            min_samples_leaf=50,
            random_state=0,
        ),
        "Random forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=10, random_state=0, n_jobs=-1
        ),
    }


def random_splits(data):
    """Careless: rows are shuffled, so one country lands on both sides of a split."""
    return list(KFold(FOLDS, shuffle=True, random_state=0).split(data))


def country_splits(data):
    """Honest: whole countries are held out, like asking about a country the model never saw."""
    return list(GroupKFold(FOLDS).split(data, groups=data["country_code"]))


def predict_out_of_fold(model, data, splits):
    """Predict every row with a model that never saw that row during training."""
    return cross_val_predict(model, data[FEATURE_COLUMNS], data[TARGET], cv=splits)


def evaluate(model, data, splits):
    """Average error in years (MAE) and R-squared, from out-of-fold predictions."""
    predictions = predict_out_of_fold(model, data, splits)
    return {
        "mae": mean_absolute_error(data[TARGET], predictions),
        "r2": r2_score(data[TARGET], predictions),
    }


def fold_maes(model, data, splits):
    """The average error inside each fold. They differ, and that spread is noise."""
    predictions = predict_out_of_fold(model, data, splits)
    return [
        mean_absolute_error(data[TARGET].iloc[test], predictions[test])
        for _, test in splits
    ]


def compare_models(data):
    """Score every model two ways: a careless split and an honest one."""
    careless = random_splits(data)
    honest = country_splits(data)
    rows = {}
    for name, model in make_models().items():
        easy = evaluate(model, data, careless)
        hard = evaluate(model, data, honest)
        rows[name] = {
            "mae_random_split": easy["mae"],
            "mae_new_countries": hard["mae"],
            "mae_fold_spread": float(np.std(fold_maes(model, data, honest))),
            "r2_new_countries": hard["r2"],
        }
    return pd.DataFrame(rows).T


def country_errors(model, data):
    """Average error per country when that country is held out. Worst first."""
    predictions = predict_out_of_fold(model, data, country_splits(data))
    errors = (data[TARGET] - predictions).abs()
    return errors.groupby(data["country"]).mean().sort_values(ascending=False)


if __name__ == "__main__":
    data = pd.read_csv(CLEAN_DATA)
    print(f"Training data: {len(data)} rows, {data['country_code'].nunique()} countries")
    print()
    print("Average error in years (lower is better), R-squared (higher is better):")
    results = compare_models(data)
    print(results.round(2).to_string())
    best = results["mae_new_countries"].idxmin()
    print()
    print(f"Best on new countries: {best}")
    print()
    errors = country_errors(make_models()[best], data)
    print(f"Hardest countries for '{best}' (average error in years):")
    print(errors.head(8).round(1).to_string())