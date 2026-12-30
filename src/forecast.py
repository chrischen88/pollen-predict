"""Forecast whether tree pollen will first reach high in the next 7 days.

Validate on training years:  python -m src.forecast
Run the final test:          python -m src.forecast --final-test
"""

import sys
from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from xgboost import XGBClassifier

from src.load_daily import DAILY_PATH, DAILY_URL, HIGH_COUNT, find_high_starts, load_daily
from src.load_pollen import download, download_pollen, load_pollen
from src.load_weather import STATIONS_PATH, load_weather, match_stations
from src.train import split_by_year, time_folds

SEASON = ["site", "state", "year"]
HIGH = HIGH_COUNT["GroupedTrees"]
DAYS_AHEAD = 7
MIN_COUNTS_AHEAD = 3  # so "no high count" means someone was looking
LAST_MONTH = 5  # forecast from January through May
WARNING_CHANCE = 0.5  # give a warning at this chance or above

SEASONAL = ["days_from_usual"]
COUNTS = ["log_count", "log_mean_7d", "log_max_so_far"]
WEATHER = ["temp_7d", "temp_change", "rain_7d", "degree_days"]

LOGISTIC_GRID = {"alpha": [100, 10, 1]}  # larger alpha gives more cautious predictions
XGB_GRID = {"n_estimators": [50, 150], "max_depth": [2, 3], "learning_rate": [0.03, 0.1]}


def usual_high_day(starts, seasons, min_seasons=3):
    """Return each season's average first high day, from earlier years only."""
    usable = starts[starts["usable"]]
    usual = []
    for season in seasons.itertuples():
        earlier = usable[
            (usable["site"] == season.site)
            & (usable["state"] == season.state)
            & (usable["year"] < season.year)
        ]["onset_day"]
        usual.append(earlier.mean() if len(earlier) >= min_seasons else np.nan)
    return seasons.assign(usual_day=usual).dropna(subset=["usual_day"])


def forecast_days(season):
    """Return one season's forecast days, with the answer and count features.

    season holds one site's counts for one year, in date order.
    """
    dates, counts = season["date"].to_numpy(), season["count"].to_numpy()
    high = np.flatnonzero(counts >= HIGH)
    # Stop at the first high count: after that there's nothing left to forecast.
    last = high[0] if len(high) else len(counts)
    rows = []
    for i in range(last):
        days_away = (dates - dates[i]) / np.timedelta64(1, "D")
        ahead = counts[(days_away > 0) & (days_away <= DAYS_AHEAD)]
        if len(ahead) < MIN_COUNTS_AHEAD or pd.Timestamp(dates[i]).month > LAST_MONTH:
            continue
        recent = counts[(days_away <= 0) & (days_away > -7)]
        rows.append(
            {
                "date": dates[i],
                "high_ahead": int((ahead >= HIGH).any()),  # the answer
                # Counts range from 0 to thousands, so use logs to even them out.
                "log_count": np.log1p(counts[i]),
                "log_mean_7d": np.log1p(recent.mean()),
                "log_max_so_far": np.log1p(counts[: i + 1].max()),
            }
        )
    return pd.DataFrame(rows)


def weather_features(weather):
    """Return weather features for every day, each using only that day and earlier."""
    daily = weather.set_index("date").asfreq("D")  # makes missing days visible
    temp = (daily["tmax_f"] + daily["tmin_f"]) / 2
    week = temp.rolling(7, min_periods=4).mean()
    # Average warmth so far this year times days elapsed, so gaps don't lower it.
    warmth = (temp - 40).clip(lower=0).groupby(temp.index.year)
    average_so_far = warmth.expanding().mean().droplevel(0)
    return pd.DataFrame(
        {
            "temp_7d": week,
            "temp_change": week - week.shift(7),
            "rain_7d": daily["rain_in"].rolling(7, min_periods=4).mean() * 7,
            "degree_days": average_so_far * temp.index.day_of_year,
        }
    )


def build_forecast_table():
    """Return one row per forecast day with its answer and features."""
    daily = load_daily(download(DAILY_URL, DAILY_PATH))
    trees = daily[daily["pollen_type"] == "GroupedTrees"]
    seasons = usual_high_day(find_high_starts(trees), trees[SEASON].drop_duplicates())
    zips = load_pollen(download_pollen())[["site", "state", "zip"]].drop_duplicates()
    seasons = seasons.merge(zips, on=["site", "state"], validate="many_to_one")

    stations = match_stations(seasons).dropna(subset=["station_id"])
    seasons = seasons.merge(stations[["site", "state", "station_id"]], on=["site", "state"])
    weather = {i: weather_features(load_weather(i)) for i in seasons["station_id"].unique()}
    counts = dict(list(trees.groupby(SEASON)))

    tables = []
    for season in seasons.itertuples():
        days = forecast_days(counts[(season.site, season.state, season.year)])
        if days.empty:
            continue
        days = days.join(weather[season.station_id], on="date")
        days["days_from_usual"] = days["date"].dt.day_of_year - season.usual_day
        tables.append(days.assign(site=season.site, state=season.state, year=season.year))
    return pd.concat(tables, ignore_index=True)


def make_logistic(columns, **settings):
    """Logistic regression, which predicts a chance from 0 to 1."""
    # The chance rises and then falls around the usual date, so let it curve.
    curve = make_pipeline(SplineTransformer(n_knots=5), StandardScaler())
    others = [column for column in columns if column not in SEASONAL]
    prepare = ColumnTransformer(
        [
            ("season", curve, SEASONAL),
            ("others", make_pipeline(SimpleImputer(), StandardScaler()), others),
        ]
    )
    return make_pipeline(prepare, LogisticRegression(max_iter=2000, **settings))


def make_xgboost(columns, **settings):
    """A small XGBoost classifier."""
    return XGBClassifier(
        subsample=0.8,  # each tree sees 80% of rows
        min_child_weight=10,  # stops trees from splitting off tiny groups
        random_state=42,
        n_jobs=1,
        **settings,
    )


MODELS = {
    "seasonal": (make_logistic, LOGISTIC_GRID, SEASONAL),  # the baseline
    "counts": (make_logistic, LOGISTIC_GRID, SEASONAL + COUNTS),
    "counts_weather": (make_logistic, LOGISTIC_GRID, SEASONAL + COUNTS + WEATHER),
    "xgboost": (make_xgboost, XGB_GRID, SEASONAL + COUNTS + WEATHER),
}


def brier(answers, chances):
    """Average squared gap between chance and outcome. Lower is better."""
    return ((chances - answers) ** 2).mean()


def tune_and_predict(name, train, later):
    """Pick settings on time folds within train, then predict the later days."""
    make_model, grid, columns = MODELS[name]
    best_score, best_settings = float("inf"), None
    for values in product(*grid.values()):
        settings = dict(zip(grid, values))
        answers, chances = [], []
        for earlier, fold in time_folds(train):
            model = make_model(columns, **settings).fit(earlier[columns], earlier["high_ahead"])
            chances.extend(model.predict_proba(fold[columns])[:, 1])
            answers.extend(fold["high_ahead"])
        score = brier(np.array(answers), np.array(chances))
        if score < best_score:
            best_score, best_settings = score, settings
    model = make_model(columns, **best_settings).fit(train[columns], train["high_ahead"])
    return model.predict_proba(later[columns])[:, 1]


def predict_all(train, later):
    return later.assign(**{name: tune_and_predict(name, train, later) for name in MODELS})


def gain_range(results, old, new, group, repeats=2000):
    """Return the Brier gain of new over old, and its likely range.

    Whole groups (sites or years) are resampled, because days within one
    aren't independent.
    """
    answers = results["high_ahead"]
    gain = (results[old] - answers) ** 2 - (results[new] - answers) ** 2
    totals = gain.groupby(results[group]).agg(["sum", "size"]).to_numpy()
    random = np.random.default_rng(42)
    samples = []
    for _ in range(repeats):
        chosen = totals[random.integers(len(totals), size=len(totals))]
        samples.append(chosen[:, 0].sum() / chosen[:, 1].sum())
    low, high = np.percentile(samples, [2.5, 97.5])
    return gain.mean(), low, high


def report(results):
    """Print scores, warnings and the comparisons we agreed on beforehand."""
    answers = results["high_ahead"]
    print(f"\n{len(results)} forecast days, {answers.mean():.0%} followed by high pollen")
    rows = {}
    for name in MODELS:
        warned = results[name] >= WARNING_CHANCE
        rows[name] = {
            "brier": round(brier(answers, results[name]), 4),
            "caught": round(warned[answers == 1].mean(), 2),
            "false_alarms": round(1 - answers[warned].mean(), 2),
            "warnings": warned.sum(),
        }
    print(pd.DataFrame(rows).T.to_string())
    print("\nBrier score by year:")
    by_year = {n: (results[n] - answers).pow(2).groupby(results["year"]).mean() for n in MODELS}
    print(pd.DataFrame(by_year).round(3).to_string())

    print("\nGain in Brier score (above 0 is better), with likely ranges:")
    for old, new, label in [
        ("seasonal", "counts", "recent counts help"),
        ("counts", "counts_weather", "weather helps"),
        ("counts_weather", "xgboost", "XGBoost beats logistic"),
    ]:
        ranges = [gain_range(results, old, new, group) for group in ("site", "year")]
        verdict = "yes" if all(low > 0 for _, low, _ in ranges) else "not shown"
        text = ", ".join(
            f"by {g} [{low:+.4f}, {high:+.4f}]" for g, (_, low, high) in zip(("site", "year"), ranges)
        )
        print(f"  {label}: {verdict}. {ranges[0][0]:+.4f}, {text}")


if __name__ == "__main__":
    table = build_forecast_table()
    final_test = "--final-test" in sys.argv
    # Run the final test once, after all choices are settled.
    print("FINAL TEST on 2020-2024" if final_test else "Validation on training years only")
    # La Jolla has so many forecast days that it can decide the result alone.
    # A win only counts if it holds both with and without it.
    for label, sites in [
        ("all_sites", table),
        ("without_la_jolla", table[table["site"] != "La Jolla"]),
    ]:
        train, test = split_by_year(sites)
        if final_test:
            results = predict_all(train, test)
        else:
            folds = time_folds(train, n_folds=6)
            results = pd.concat([predict_all(earlier, later) for earlier, later in folds])
        results = results.reset_index(drop=True)
        name = "test" if final_test else "validation"
        path = STATIONS_PATH.with_name(f"forecast_{name}_{label}.csv")
        results.to_csv(path, index=False)
        print(f"\n===== {label} =====")
        report(results)
