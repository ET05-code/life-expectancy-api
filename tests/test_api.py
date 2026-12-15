import pytest
from fastapi.testclient import TestClient

import api
import build_model
from test_train import make_data

GOOD = dict(
    gdp_per_capita=5000,
    internet_users=50,
    urban_population=55,
    health_spending=5,
    fertility_rate=3.0,
)


@pytest.fixture(scope="module")
def client():
    bundle = build_model.build_bundle(make_data())
    return TestClient(api.create_app(bundle=bundle))


def test_health_is_ok_when_the_model_is_there(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_says_503_when_the_model_file_is_missing(tmp_path):
    broken = TestClient(api.create_app(model_path=tmp_path / "missing.joblib"))
    response = broken.get("/health")
    assert response.status_code == 503
    assert "build_model.py" in response.json()["detail"]


def test_model_info_reports_the_honest_error_and_the_limits(client):
    info = client.get("/model").json()
    assert info["typical_error_years"] > 0
    assert len(info["features"]) == 5
    assert info["trained_on_countries"] == 30
    assert len(info["limitations"]) >= 3


def test_predict_returns_years_with_one_decimal(client):
    response = client.post("/predict", json=GOOD)
    assert response.status_code == 200
    body = response.json()
    assert 40 < body["life_expectancy_years"] < 90
    assert body["life_expectancy_years"] == round(body["life_expectancy_years"], 1)
    assert body["typical_error_years"] > 0


def test_better_indicators_predict_a_longer_life(client):
    poorer = dict(gdp_per_capita=500, internet_users=5, urban_population=25, health_spending=3, fertility_rate=5.5)
    richer = dict(gdp_per_capita=40000, internet_users=90, urban_population=85, health_spending=9, fertility_rate=1.7)
    low = client.post("/predict", json=poorer).json()["life_expectancy_years"]
    high = client.post("/predict", json=richer).json()["life_expectancy_years"]
    assert high > low


@pytest.mark.parametrize(
    "change",
    [
        {"gdp_per_capita": 0},
        {"gdp_per_capita": -5},
        {"internet_users": 150},
        {"urban_population": -1},
        {"health_spending": 80},
        {"fertility_rate": 0},
        {"gdp_per_capita": "a lot"},
    ],
)
def test_predict_rejects_values_that_cannot_be_real(client, change):
    response = client.post("/predict", json={**GOOD, **change})
    assert response.status_code == 422


def test_predict_rejects_a_missing_field_and_names_it(client):
    body = {name: value for name, value in GOOD.items() if name != "fertility_rate"}
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert "fertility_rate" in response.text


def test_predict_rejects_unknown_fields(client):
    response = client.post("/predict", json={**GOOD, "height": 170})
    assert response.status_code == 422


def test_predict_rejects_an_empty_body(client):
    assert client.post("/predict", json={}).status_code == 422


def test_home_redirects_to_the_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/docs"
    assert client.get("/docs").status_code == 200


def test_the_real_app_starts_without_loading_the_model():
    assert api.app.title == "Life expectancy predictor"