"""Predict the first day of high tree pollen, a cleaner target than CDC's start date.

Validate on training years:  python -m src.trees
Run the final test:          python -m src.trees --final-test
"""

import sys

from src.evaluate import report_errors
from src.features import add_past_average, build_features
from src.load_daily import DAILY_PATH, DAILY_URL, find_high_starts, load_daily
from src.load_pollen import download, download_pollen, load_pollen
from src.load_weather import STATIONS_PATH, load_weather, match_stations
from src.train import fit_and_predict, split_by_year, validate

PREDICTIONS_PATH = STATIONS_PATH.with_name("tree_test_predictions.csv")


def select_tree_seasons(starts, pollen):
    """Keep usable tree seasons and add each site's ZIP from the yearly file."""
    trees = starts[starts["usable"] & (starts["pollen_type"] == "GroupedTrees")]
    # The daily file has no ZIPs. A few of its sites aren't in the yearly file,
    # so they have no location and are left out.
    zips = pollen[["site", "state", "zip"]].drop_duplicates()
    return trees.merge(zips, on=["site", "state"], validate="many_to_one")


def build_tree_features():
    """Return one row per usable tree season with its target and features."""
    starts = find_high_starts(load_daily(download(DAILY_URL, DAILY_PATH)))
    seasons = add_past_average(select_tree_seasons(starts, load_pollen(download_pollen())))
    # Match again: these seasons need different sites and winters covered.
    stations = match_stations(seasons)
    weather = {i: load_weather(i) for i in stations["station_id"].dropna().unique()}
    return build_features(seasons, stations, weather)


if __name__ == "__main__":
    train, test = split_by_year(build_tree_features())
    if "--final-test" in sys.argv:
        # Don't change the models after seeing this and run it again: the test
        # years would no longer be unseen.
        print(f"Training on {len(train)} seasons, testing on {len(test)}:")
        results = fit_and_predict(train, test)
        results.to_csv(PREDICTIONS_PATH, index=False)
    else:
        print("Validation on training years only. Settings chosen for each year:")
        results = validate(train)
    report_errors(results)
