"""Tests use small made-up inputs with answers you can check by hand."""

import pandas as pd
import pytest

from src.features import (
    add_past_average,
    average_temperature,
    build_features,
    days_since_freeze,
    growing_degree_days,
    total_rainfall,
    weather_window,
)

# Every weather feature goes in this list, so each one gets the leakage test.
WEATHER_FEATURES = [
    average_temperature,
    days_since_freeze,
    growing_degree_days,
    total_rainfall,
]


def make_weather(start, end, tmax=60.0, tmin=40.0):
    dates = pd.date_range(start, end)
    return pd.DataFrame({"date": dates, "tmax_f": tmax, "tmin_f": tmin, "rain_in": 0.0})


def test_growing_degree_days_adds_warmth_above_base():
    # Daily mean is 20, which adds nothing, except on two warmer days.
    weather = make_weather("2020-01-01", "2020-02-15", tmax=30.0, tmin=10.0)
    weather.loc[0, ["tmax_f", "tmin_f"]] = [60.0, 40.0]  # mean 50
    weather.loc[1, ["tmax_f", "tmin_f"]] = [50.0, 40.0]  # mean 45
    assert growing_degree_days(weather, 2020) == pytest.approx(10 + 5)
    assert growing_degree_days(weather, 2020, base_f=45) == pytest.approx(5)


def test_totals_are_scaled_up_for_missing_days():
    weather = make_weather("2019-12-01", "2020-02-15")
    weather["rain_in"] = 0.1
    gaps = weather.drop(index=[3, 40, 50, 60])
    assert total_rainfall(weather, 2020) == pytest.approx(7.7)
    assert total_rainfall(gaps, 2020) == pytest.approx(7.7)
    assert growing_degree_days(gaps, 2020) == pytest.approx(460)


def test_average_temperature():
    weather = make_weather("2019-12-01", "2020-02-15")
    assert average_temperature(weather, 2020) == 50


def test_days_since_freeze():
    weather = make_weather("2019-12-01", "2020-02-15")
    assert days_since_freeze(weather, 2020) == 77  # no freeze this winter
    weather.loc[weather["date"] == "2019-12-20", "tmin_f"] = 20.0
    weather.loc[weather["date"] == "2020-02-05", "tmin_f"] = 32.0  # 32 counts
    assert days_since_freeze(weather, 2020) == 10


@pytest.mark.parametrize("feature", WEATHER_FEATURES)
def test_features_are_missing_without_weather(feature):
    assert pd.isna(feature(make_weather("2019-01-01", "2019-01-03"), 2020))


def test_growing_degree_days_starts_january_1():
    # 46 days at 10 degrees above base; December must not count.
    weather = make_weather("2019-12-01", "2020-02-15")
    assert growing_degree_days(weather, 2020) == 460


@pytest.mark.parametrize("year", [2020, 2021])  # leap year and normal year
def test_window_runs_from_december_1_through_february_15(year):
    weather = make_weather(f"{year - 1}-11-01", f"{year}-04-30")
    dates = weather_window(weather, year, "12-01")["date"]
    assert dates.min() == pd.Timestamp(f"{year - 1}-12-01")
    assert dates.max() == pd.Timestamp(f"{year}-02-15")


@pytest.mark.parametrize("feature", WEATHER_FEATURES)
@pytest.mark.parametrize("extreme", [-999.0, 999.0])  # -999 would add a freeze
def test_weather_after_february_15_changes_nothing(feature, extreme):
    weather = make_weather("2019-12-01", "2020-04-30")
    before = feature(weather, 2020)
    later = weather["date"] > "2020-02-15"
    weather.loc[later, ["tmax_f", "tmin_f", "rain_in"]] = extreme
    assert feature(weather, 2020) == before


def test_past_average_uses_only_earlier_seasons_after_cutoff():
    pollen = pd.DataFrame(
        {
            "site": "A",
            "state": "XX",
            "pollen_type": "GroupedTrees",
            "year": [2005, 2001, 2002, 2003, 2004],
            "onset_day": [200.0, 80.0, 46.0, 90.0, 100.0],  # 2002 is dropped
        }
    )
    result = add_past_average(pollen, min_seasons=3)
    assert result["year"].tolist() == [2005]
    assert result.loc[0, "past_avg_onset"] == 90
    assert result.loc[0, "days_from_avg"] == 110


def test_build_features_uses_each_sites_own_station_and_year():
    seasons = pd.DataFrame({"site": ["A", "B"], "state": "XX", "year": [2020, 2021]})
    stations = pd.DataFrame({"site": ["B", "A"], "state": "XX", "station_id": ["S2", "S1"]})
    weather = {
        "S1": make_weather("2018-12-01", "2021-04-30", tmax=60.0),
        "S2": make_weather("2018-12-01", "2021-04-30", tmax=80.0),
    }
    result = build_features(seasons, stations, weather)
    assert result["avg_temp_f"].tolist() == [50, 60]
    assert not result.isna().any().any()
