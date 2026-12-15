import pytest

import build_model
import predictor
from test_train import make_data

GOOD_INPUTS = dict(
    gdp_per_capita=5000.0,
    internet_users=50.0,
    urban_population=55.0,
    health_spending=5.0,
    fertility_rate=3.0,
)


@pytest.fixture(scope="module")
def bundle():
    return build_model.build_bundle(make_data())


def test_bundle_describes_the_model_and_its_data(bundle):
    assert bundle["features"] == [
        "gdp_per_capita",
        "internet_users",
        "urban_population",
        "health_spending",
        "fertility_rate",
    ]
    assert bundle["trained_on_countries"] == 30
    assert bundle["trained_on_rows"] == 180
    assert bundle["years"] == [2000, 2005]
    assert 0 < bundle["typical_error_years"] < 3
    assert bundle["r2_new_countries"] > 0.9


def test_saved_model_gives_the_same_answer_after_loading(bundle, tmp_path):
    path = tmp_path / "saved" / "model.joblib"
    build_model.save_bundle(bundle, path)
    loaded = predictor.load_bundle(path)
    assert predictor.predict(loaded, GOOD_INPUTS) == predictor.predict(bundle, GOOD_INPUTS)


def test_predict_returns_a_plausible_number(bundle):
    assert 40 < predictor.predict(bundle, GOOD_INPUTS) < 90


def test_better_indicators_give_a_longer_life(bundle):
    poorer = dict(gdp_per_capita=500.0, internet_users=5.0, urban_population=25.0, health_spending=3.0, fertility_rate=5.5)
    richer = dict(gdp_per_capita=40000.0, internet_users=90.0, urban_population=85.0, health_spending=9.0, fertility_rate=1.7)
    assert predictor.predict(bundle, richer) > predictor.predict(bundle, poorer)


def test_predict_names_missing_inputs(bundle):
    inputs = dict(GOOD_INPUTS)
    del inputs["fertility_rate"]
    with pytest.raises(ValueError, match="fertility_rate"):
        predictor.predict(bundle, inputs)


def test_predict_rejects_unknown_inputs(bundle):
    with pytest.raises(ValueError, match="height"):
        predictor.predict(bundle, {**GOOD_INPUTS, "height": 170})


def test_predict_rejects_gdp_that_is_not_positive(bundle):
    with pytest.raises(ValueError, match="gdp_per_capita"):
        predictor.predict(bundle, {**GOOD_INPUTS, "gdp_per_capita": 0})


def test_predict_rejects_nan(bundle):
    with pytest.raises(ValueError, match="real number"):
        predictor.predict(bundle, {**GOOD_INPUTS, "internet_users": float("nan")})


@pytest.mark.skipif(not predictor.MODEL_PATH.exists(), reason="run build_model.py first")
def test_the_saved_real_model_loads_and_predicts():
    real = predictor.load_bundle()
    assert 30 < predictor.predict(real, GOOD_INPUTS) < 90
    assert real["typical_error_years"] < 5