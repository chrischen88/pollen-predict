"""Tests use small made-up counts with answers you can check by hand."""

import pandas as pd

from src.load_daily import find_high_starts


def make_counts(days):
    """Turn {date: count} into tree counts for one site."""
    dates = pd.to_datetime(list(days))
    return pd.DataFrame(
        {
            "site": "A",
            "state": "XX",
            "pollen_type": "GroupedTrees",
            "date": dates,
            "year": dates.year,
            "count": list(days.values()),
        }
    )


def test_finds_first_high_day_after_a_lower_count():
    counts = {"2020-03-01": 5, "2020-03-04": 89, "2020-03-06": 90, "2020-03-07": 500}
    start = find_high_starts(make_counts(counts)).iloc[0]
    assert start["onset_day"] == 66  # March 6 in a leap year
    assert start["gap_days"] == 2
    assert start["usable"]


def test_not_usable_when_first_count_is_already_high():
    # Last year's low count must not make this season look usable.
    counts = {"2019-12-31": 0, "2020-01-02": 200, "2020-01-03": 10, "2020-01-04": 300}
    start = find_high_starts(make_counts(counts)).iloc[0]
    assert start["onset_day"] == 2
    assert not start["usable"]


def test_not_usable_after_a_long_gap():
    start = find_high_starts(make_counts({"2020-03-01": 5, "2020-03-09": 200})).iloc[0]
    assert not start["usable"]


def test_leaves_out_seasons_that_never_get_high():
    assert find_high_starts(make_counts({"2020-03-01": 5, "2020-03-02": 89})).empty
