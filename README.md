# Life expectancy predictor

![tests](https://github.com/ET05-code/life-expectancy-api/actions/workflows/tests.yml/badge.svg)

A small machine-learning project: send five national indicators (income, internet use, urbanisation, health spending, fertility) to a web API and get back a predicted life expectancy in years. Built from World Bank data for 191 countries, 2000-2023.

It is a learning project, so the focus is on **honest evaluation** and **tested code**, not on squeezing out the last bit of accuracy.

## Results

Models were compared by holding out whole countries, so each score answers one question: *how well does the model do on a country it has never seen?*

| Model | Error on new countries (years) | R-squared | Error with a careless random split |
|---|---|---|---|
| Baseline: always predict the average | 7.04 | -0.02 | 6.97 |
| **Linear regression (chosen)** | **2.86** | **0.79** | 2.81 |
| Gradient boosting, simpler | 2.88 | 0.78 | 2.37 |
| Random forest | 3.04 | 0.76 | 1.96 |
| Gradient boosting | 3.07 | 0.75 | 1.71 |

**The chosen model is typically off by about 2.9 years** on a country it has not seen.

The four real models are within about 0.2 years of each other, which is the size of the fold-to-fold noise, so the simplest one was chosen.

The last column is the trap. A random split puts Cameroon 2010 in training and Cameroon 2011 in the test set, so flexible models look much better than they are (gradient boosting: 1.71 years instead of 3.07) because they have effectively seen the answer. Holding out whole countries removes that leak.

## Use the API

```bash
python -m uvicorn api:app
```

Open http://127.0.0.1:8000 for the interactive docs, or call it directly:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gdp_per_capita": 1700, "internet_users": 45, "urban_population": 58, "health_spending": 3.5, "fertility_rate": 4.2}'
```

```json
{"life_expectancy_years": 64.9, "typical_error_years": 2.86}
```

| Endpoint | What it does |
|---|---|
| `POST /predict` | Predict life expectancy from the five indicators. Out-of-range values get a clear 422 error. |
| `GET /model` | The model's honest error, what it was trained on, and its known limitations. |
| `GET /health` | `200` when the model is loaded, `503` when it is not. |

## Run it yourself

```bash
python -m venv .venv
source .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q                  # 57 tests, none need the internet
```

To rebuild everything from scratch:

```bash
python fetch_data.py     # download World Bank data -> data/life_expectancy.csv
python clean.py          # clean it -> data/clean.csv
python train.py          # compare models with an honest split
python build_model.py    # train the chosen model -> model/life_expectancy_model.joblib
```

## Data and decisions

- **Source:** World Bank, World Development Indicators (CC BY 4.0). Life expectancy is the target. The inputs are GDP per capita, internet users, urban population, health spending and fertility rate.
- **Download:** the World Bank's JSON data service timed out during development, so `fetch_data.py` uses its bulk CSV download instead.
- **Left out on purpose:** infant mortality and similar measures, because they are close to a restatement of the answer.
- **Rows with any missing value were dropped** (5,208 rows down to 4,344, 217 countries down to 191). Dropped rows average 73.0 years against 70.5 for kept rows: they are mostly small territories and micro-states.
- **Central African Republic was excluded:** its series swings 20-40 years between neighbouring years (14.7 in 2009, 46.9 in 2010), which I could not trust. Other big one-year drops (Haiti 2010, Myanmar 2008, Syria, Gaza, COVID years) look like real events and were kept.

## Limitations

- It predicts a country-level average, not the lifespan of a person.
- Worst held-out errors: Lesotho 15.7 years, Eswatini 15.4, South Africa 11.9, Nauru 11.8, Botswana 10.3, Namibia 10.1. For southern Africa this is probably because the inputs say nothing about disease burden such as HIV. I did not test that explanation.
- Not meant for tiny states and territories, which report too little data to be in the training set.
- Inputs near the edge of what the API accepts are extrapolation: the highest case I tried gave 89.2 years, higher than any real country.
- Accuracy was measured on 2000-2023 data and has not been checked on future years.

## Project layout

| File | Purpose |
|---|---|
| `fetch_data.py` | Download and reshape the World Bank data |
| `clean.py` | Cleaning rules, with the reasons written down |
| `explore.py` | First look at the data |
| `train.py` | Model comparison with honest splits |
| `build_model.py` | Train and save the chosen model |
| `predictor.py` | Load the model and predict, with input checks |
| `api.py` | The FastAPI app |
| `tests/` | 57 tests |

## Ideas for next steps

- Add a feature for disease burden and see whether southern Africa improves.
- Test on future years: train up to 2015 and score 2016-2023.
- Warn in the response when the prediction is outside the range seen in training.