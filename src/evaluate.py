"""Score the models by mean absolute error (MAE) in days."""

import numpy as np
import pandas as pd

MODELS = ["baseline", "ridge", "xgboost"]


def baseline_predictions(seasons):
    """Past-average baseline: always predict 0 days early or late."""
    return np.zeros(len(seasons))


def error_table(results, by):
    """Return each model's MAE and the number of seasons for each group."""
    errors = results[MODELS].sub(results["days_from_avg"], axis=0).abs()
    groups = errors.groupby([results[column] for column in by])
    table = groups.mean().round(1)
    table["seasons"] = groups.size()  # small groups give noisy errors
    return table


def report_errors(results):
    """Print MAE overall, by pollen type, by year and by site.

    results needs days_from_avg and one column of predictions per model, so
    every model is scored on exactly the same seasons.
    """
    overall = results[MODELS].sub(results["days_from_avg"], axis=0).abs().mean()
    print(f"\nMAE in days, {len(results)} seasons:\n{overall.round(2).to_string()}")
    for by in (["pollen_type"], ["year"], ["site", "state"]):
        print(f"\nBy {by[0]}:\n{error_table(results, by).to_string()}")

    beaten_by = [m for m in ("baseline", "ridge") if overall["xgboost"] >= overall[m]]
    if beaten_by:
        print(f"\nXGBoost does NOT win: it doesn't beat {' or '.join(beaten_by)}.")
    else:
        gain = overall.drop("xgboost").min() - overall["xgboost"]
        print(f"\nXGBoost has the lowest error, by {gain:.2f} days.")


# TODO: score the final models once on the 2020-2024 test seasons. Do this only
#       after all design choices are settled, or the test stops being fair.
