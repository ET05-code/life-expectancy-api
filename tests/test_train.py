import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

import train
from clean import FEATURE_COLUMNS, TARGET


def make_data(countries=30, years=6, seed=0):
    """Fake data where life expectancy follows the features, plus noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for number in range(countries):
        base = rng.uniform(0, 1)
        for year in range(2000, 2000 + years):
            urban = 20 + 70 * base + rng.normal(0, 2)
            gdp = np.exp(6 + 4 * base + rng.normal(0, 0.1))
            rows.append(
                {
                    "country_code": f"C{number:02d}",
                    "country": f"Country {number}",
                    "year": year,
                    "gdp_per_capita": gdp,
                    "internet_users": 100 * base,
                    "urban_population": urban,
                    "health_spending": 3 + 6 * base,
                    "fertility_rate": 6 - 4 * base,
                    TARGET: 45 + 30 * base + rng.normal(0, 1),
                }
            )
    return pd.DataFrame(rows)


def test_there_are_five_models_and_a_baseline_comes_first():
    names = list(train.make_models())
    assert len(names) == 5
    assert names[0].startswith("Baseline")
    assert "Random forest" in names


def test_models_beat_the_baseline_on_data_with_a_real_pattern():
    results = train.compare_models(make_data())
    baseline = results.iloc[0]["mae_new_countries"]
    assert results.loc["Linear regression", "mae_new_countries"] < baseline / 2
    assert results.loc["Gradient boosting", "mae_new_countries"] < baseline / 2
    assert results.loc["Linear regression", "r2_new_countries"] > 0.9


def test_baseline_r2_is_about_zero_for_new_countries():
    results = train.compare_models(make_data())
    assert abs(results.iloc[0]["r2_new_countries"]) < 0.2


def test_random_splits_flatter_a_model_that_memorises_countries():
    # Every country has its own life expectancy that the features do not explain,
    # but its features are fixed, so a model can recognise the country.
    rng = np.random.default_rng(1)
    rows = []
    for number in range(40):
        fixed = rng.uniform(0, 100)
        offset = rng.uniform(40, 80)
        for year in range(2000, 2008):
            row = {name: fixed for name in FEATURE_COLUMNS}
            row.update(country_code=f"C{number}", country=f"C{number}", year=year, **{TARGET: offset})
            rows.append(row)
    data = pd.DataFrame(rows)
    model = DecisionTreeRegressor(random_state=0)
    careless = train.evaluate(model, data, train.random_splits(data))
    honest = train.evaluate(model, data, train.country_splits(data))
    assert careless["mae"] < 1.0
    assert honest["mae"] > 5 * careless["mae"]


def test_evaluate_returns_mae_and_r2():
    data = make_data()
    scores = train.evaluate(train.make_linear_model(), data, train.country_splits(data))
    assert set(scores) == {"mae", "r2"}
    assert scores["mae"] >= 0


def test_country_errors_has_one_row_per_country_worst_first():
    data = make_data(countries=12)
    errors = train.country_errors(train.make_linear_model(), data)
    assert len(errors) == 12
    assert errors.is_monotonic_decreasing


def test_country_splits_never_put_a_country_on_both_sides():
    data = make_data()
    for train_rows, test_rows in train.country_splits(data):
        train_countries = set(data.iloc[train_rows]["country_code"])
        test_countries = set(data.iloc[test_rows]["country_code"])
        assert not train_countries & test_countries


def test_random_splits_do_mix_countries_across_sides():
    data = make_data()
    train_rows, test_rows = train.random_splits(data)[0]
    shared = set(data.iloc[train_rows]["country_code"]) & set(data.iloc[test_rows]["country_code"])
    assert shared


def test_fold_maes_gives_one_error_per_fold():
    data = make_data()
    errors = train.fold_maes(train.make_linear_model(), data, train.country_splits(data))
    assert len(errors) == train.FOLDS
    assert all(error >= 0 for error in errors)


def test_compare_models_reports_the_spread_between_folds():
    results = train.compare_models(make_data())
    assert list(results.columns) == [
        "mae_random_split",
        "mae_new_countries",
        "mae_fold_spread",
        "r2_new_countries",
    ]
    assert (results["mae_fold_spread"] >= 0).all()