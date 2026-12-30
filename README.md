# Pollen season start predictor

Predicts how many days early or late pollen season will start at US sites, using only information available by February 15. "Early" and "late" are relative to the past average for that site and pollen type.

**Status:** everything works except the final 2020-2024 test, which hasn't been run. In validation on training years, ridge does best and XGBoost doesn't win. See `DESIGN.md` for results.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.load_pollen
python -m src.load_weather   # the first run downloads about 200 MB
python -m src.features
python -m src.train
python -m pytest
```

On a Mac, XGBoost may also need `brew install libomp`.

If the download fails, save the [CDC file](https://data.cdc.gov/api/v3/views/rq2k-zaqh/export.csv?accessType=DOWNLOAD) as `data/raw/pollen.csv`.

## Files

| File | Purpose |
|---|---|
| `notebooks/01_explore.ipynb` | First look at the pollen data |
| `src/load_pollen.py` | Downloads and cleans the CDC data |
| `src/load_weather.py` | Matches sites to NOAA stations and loads weather |
| `src/features.py` | Builds the target and features |
| `src/train.py` | Splits by year and trains, tunes and validates the models |
| `src/evaluate.py` | Scores models by mean absolute error; the final test is a TODO |
| `tests/test_features.py` | Checks the features and guards against leakage |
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
