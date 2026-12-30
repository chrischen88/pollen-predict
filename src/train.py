"""Train the models and compare them on the training years only.

Run: python -m src.train
"""

from functools import partial
from itertools import product

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.evaluate import baseline_predictions, report_errors
from src.load_weather import STATIONS_PATH

FEATURES_PATH = STATIONS_PATH.with_name("features.csv")
LAST_TRAIN_YEAR = 2019
TARGET = "days_from_avg"

CATEGORICAL = ["site", "pollen_type"]
NUMERIC = [
    "past_avg_onset",
    "avg_temp_f",
    "total_rain_in",
    "days_since_freeze",
    "growing_degree_days",
]

# Larger alpha pulls ridge's weights closer to 0, giving more cautious predictions.
RIDGE_GRID = {"alpha": [1, 10, 100, 1000]}

# The dataset is small, so every option here is a cautious one.
XGB_GRID = {
    "n_estimators": [50, 200],  # number of trees, each correcting the ones before
    "max_depth": [1, 2, 3],  # questions each tree can ask in a row
    "learning_rate": [0.02, 0.05],  # how much each tree changes the prediction
}


def split_by_year(df):
    """Train on years through 2019 and test on later years."""
    # A random split would let the model learn from the future.
    return df[df["year"] <= LAST_TRAIN_YEAR], df[df["year"] > LAST_TRAIN_YEAR]


def time_folds(train, n_folds=4):
    """Yield (earlier years, next year) for each of the last n_folds years."""
    if train["year"].max() > LAST_TRAIN_YEAR:
        raise ValueError("Test years must not be used for tuning.")
    for year in sorted(train["year"].unique())[-n_folds:]:
        yield train[train["year"] < year], train[train["year"] == year]


def make_ridge(numeric=NUMERIC, **settings):
    """Ridge regression: a linear model that discourages large weights.

    Columns not listed in CATEGORICAL or numeric are ignored.
    """
    prepare = ColumnTransformer(
        [
            # One yes/no column per site and pollen type. New sites get all 0s.
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            # Ridge penalizes weights by size, so features need the same scale.
            ("numbers", make_pipeline(SimpleImputer(), StandardScaler()), numeric),
        ]
    )
    return make_pipeline(prepare, Ridge(**settings))


def make_xgboost(**settings):
    """A small XGBoost model. Trees don't need scaled or filled-in numbers."""
    prepare = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
        remainder="passthrough",
    )
    model = XGBRegressor(
        subsample=0.8,  # each tree sees 80% of rows, which reduces memorizing
        random_state=42,  # makes results repeatable
        n_jobs=1,  # extra threads don't help on data this small
        **settings,
    )
    return make_pipeline(prepare, model)


def tune_and_fit(make_model, grid, train):
    """Pick the settings with the lowest error on time folds, then fit on all of train."""
    columns = CATEGORICAL + NUMERIC
    best_error, best_settings = float("inf"), None
    for values in product(*grid.values()):
        settings = dict(zip(grid, values))
        actual, predicted = [], []
        for earlier, later in time_folds(train):
            model = make_model(**settings).fit(earlier[columns], earlier[TARGET])
            actual.extend(later[TARGET])
            predicted.extend(model.predict(later[columns]))
        error = mean_absolute_error(actual, predicted)
        if error < best_error:
            best_error, best_settings = error, settings
    model = make_model(**best_settings).fit(train[columns], train[TARGET])
    return model, best_settings


def train_ridge(train):
    return tune_and_fit(make_ridge, RIDGE_GRID, train)


def train_ridge_no_weather(train):
    """Ridge without weather, to show how much the weather features add."""
    make_model = partial(make_ridge, numeric=["past_avg_onset"])
    return tune_and_fit(make_model, RIDGE_GRID, train)


def train_xgboost(train):
    return tune_and_fit(make_xgboost, XGB_GRID, train)


def fit_and_predict(train, later):
    """Tune and fit every model on train, then predict the later seasons."""
    columns = CATEGORICAL + NUMERIC
    ridge, ridge_settings = train_ridge(train)
    no_weather, _ = train_ridge_no_weather(train)
    xgb, xgb_settings = train_xgboost(train)
    print(f"{later['year'].min()}-{later['year'].max()}", ridge_settings, xgb_settings)
    return later.assign(
        baseline=baseline_predictions(later),
        ridge=ridge.predict(later[columns]),
        ridge_no_weather=no_weather.predict(later[columns]),
        xgboost=xgb.predict(later[columns]),
    )


def validate(train, n_years=6):
    """Predict each of the last n_years using models tuned only on earlier years.

    Tuning is repeated for every year. Scoring on the same years used to pick
    the settings would make the tuned models look better than they are.
    """
    results = [fit_and_predict(earlier, later) for earlier, later in time_folds(train, n_years)]
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    train, _ = split_by_year(pd.read_csv(FEATURES_PATH))  # test years are set aside
    print("Validation on training years only. Settings chosen for each year:")
    report_errors(validate(train))
