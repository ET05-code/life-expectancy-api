"""A small web API: send five country indicators, get a life expectancy back."""

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

import predictor

LIMITATIONS = [
    "Predicts the average for a whole country, not the lifespan of one person.",
    "Typical error on a country the model has not seen is the figure in typical_error_years.",
    "In testing, Lesotho, Eswatini, South Africa and Botswana were off by 10 to 16 years, "
    "probably because the inputs say nothing about disease burden such as HIV.",
    "Not meant for tiny states and territories: they report too little data to be in the training set.",
]


class Indicators(BaseModel):
    """The five numbers the model needs. Ranges are what a real country could have."""

    model_config = ConfigDict(extra="forbid")

    gdp_per_capita: float = Field(gt=0, le=300_000, description="GDP per person, current US dollars")
    internet_users: float = Field(ge=0, le=100, description="Percent of people using the internet")
    urban_population: float = Field(ge=0, le=100, description="Percent of people living in cities")
    health_spending: float = Field(ge=0, le=30, description="Health spending as percent of GDP")
    fertility_rate: float = Field(gt=0, le=10, description="Births per woman")


class Prediction(BaseModel):
    life_expectancy_years: float
    typical_error_years: float


def get_bundle(request: Request):
    """Load the saved model the first time it is needed, then reuse it."""
    app = request.app
    if app.state.bundle is None:
        try:
            app.state.bundle = predictor.load_bundle(app.state.model_path)
        except FileNotFoundError:
            raise HTTPException(503, "Model file not found. Run build_model.py first.")
    return app.state.bundle


def create_app(bundle=None, model_path=predictor.MODEL_PATH):
    """Build the app. Tests pass in their own model instead of the saved one."""
    app = FastAPI(title="Life expectancy predictor", version="1.0.0")
    app.state.bundle = bundle
    app.state.model_path = model_path

    @app.get("/", include_in_schema=False)
    def home():
        return RedirectResponse("/docs")

    @app.get("/health")
    def health(bundle=Depends(get_bundle)):
        return {"status": "ok"}

    @app.get("/model")
    def model_info(bundle=Depends(get_bundle)):
        return {
            "features": bundle["features"],
            "typical_error_years": bundle["typical_error_years"],
            "r2_new_countries": bundle["r2_new_countries"],
            "trained_on_countries": bundle["trained_on_countries"],
            "years": bundle["years"],
            "limitations": LIMITATIONS,
        }

    @app.post("/predict", response_model=Prediction)
    def predict(indicators: Indicators, bundle=Depends(get_bundle)):
        years = predictor.predict(bundle, indicators.model_dump())
        return Prediction(
            life_expectancy_years=round(years, 1),
            typical_error_years=bundle["typical_error_years"],
        )

    return app


app = create_app()