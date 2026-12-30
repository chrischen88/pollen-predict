# Pollen season start predictor

Predicts how many days early or late pollen season will start at US sites, using only information available by February 15. "Early" and "late" are relative to the past average for that site and pollen type.

**Result:** no model beat the past average on the 2020-2024 test seasons. The past average was off by 18.5 days on average, XGBoost by 19.6 and ridge by 19.7. See `FINDINGS.md` for details.

**What did work:** recent pollen counts clearly improve a 7-day forecast of the first high tree pollen, using simple logistic regression. Weather and XGBoost didn't add anything clear.

**Warning:** most tree start dates mainly show when a station began counting, so those tree results don't tell us whether weather matters. A follow-up with cleaner dates gave a small gain for ridge that could be chance. See `FINDINGS.md`.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.load_pollen
python -m src.load_weather   # the first run downloads about 200 MB
python -m src.features
python -m src.load_daily     # first high-pollen days, about 40 MB
python -m src.trees          # tree follow-up on training years
python -m src.forecast       # 7-day forecast on training years
python -m src.train      # validation on training years
python -m src.evaluate   # the final test; don't tune the models to these results
python -m pytest
```

On a Mac, XGBoost may also need `brew install libomp`.

If the download fails, save the [CDC file](https://data.cdc.gov/api/v3/views/rq2k-zaqh/export.csv?accessType=DOWNLOAD) as `data/raw/pollen.csv`.

## Files

| File | Purpose |
|---|---|
| `notebooks/01_explore.ipynb` | First look at the pollen data |
| `src/load_pollen.py` | Downloads and cleans the CDC data |
| `src/load_daily.py` | Finds the first high-pollen day from CDC's daily counts |
| `src/trees.py` | Follow-up: predicts the first day of high tree pollen |
| `src/forecast.py` | Forecasts whether tree pollen will reach high in the next 7 days |
| `src/load_weather.py` | Matches sites to NOAA stations and loads weather |
| `src/features.py` | Builds the target and features |
| `src/train.py` | Splits by year and trains, tunes and validates the models |
| `src/evaluate.py` | Scores models by mean absolute error and runs the final test |
| `tests/test_features.py` | Checks the features and guards against leakage |
| `tests/test_load_daily.py` | Checks the first high-pollen day and which seasons are usable |
| `tests/test_trees.py` | Checks which seasons the tree follow-up uses |
| `tests/test_forecast.py` | Checks the forecast's answers and that it never looks ahead |
| `tests/test_train.py` | Checks that training never looks ahead |
| `tests/test_load_weather.py` | Checks unit conversion and station matching |

## Choices

- **Cutoff:** no weather after February 15. Seasons that started by then are dropped.
- **Past average:** uses only earlier seasons that also started after February 15, and needs at least 3.
- **Sites:** stations in the same city stay separate because their counts and histories differ.
- **One model:** trees and weeds share a model, with errors also reported by type.
- **Split:** train through 2019 and test on 2020-2024. Tune on training years only.

## Limits

- The data covers grouped trees and grouped weeds. CDC left out grass.
- The cutoff removes 47% of tree seasons with a known start, mostly in warm places, so results mainly describe cooler ones.
- Each site has at most five test seasons per pollen type, so site errors will be noisy.
- Many weed seasons start months after February 15 and may be hard to predict.
