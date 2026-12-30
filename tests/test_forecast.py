"""Check the forecast's answers and that features never look ahead."""

import numpy as np
import pandas as pd

from src.forecast import COUNTS, forecast_days, usual_high_day, weather_features


def make_season(counts, start="2019-03-01"):
    return pd.DataFrame({"date": pd.date_range(start, periods=len(counts)), "count": counts})


def test_answer_covers_exactly_the_next_7_days():
    days = forecast_days(make_season([0] * 10 + [90] + [0] * 5))
    # High falls on March 11, so forecasts from March 4 on should say yes.
    assert days["high_ahead"].tolist() == [0] * 3 + [1] * 7
    assert days["date"].max() == pd.Timestamp("2019-03-10")  # none from the high day on


def test_skips_days_with_too_few_counts_ahead():
    assert len(forecast_days(make_season([0] * 5))) == 2


def test_count_features_ignore_later_counts():
    before = forecast_days(make_season([1, 2, 3, 4, 5, 6, 7, 8]))
    after = forecast_days(make_season([1, 2, 3, 4, 80, 80, 80, 80]))
    pd.testing.assert_frame_equal(before[COUNTS].head(4), after[COUNTS].head(4))


def test_weather_features_ignore_later_weather():
    dates = pd.date_range("2018-12-01", "2019-04-30")
    weather = pd.DataFrame({"date": dates, "tmax_f": 60.0, "tmin_f": 40.0, "rain_in": 0.1})
    changed = weather.copy()
    changed.loc[changed["date"] > "2019-03-01", ["tmax_f", "tmin_f", "rain_in"]] = 999.0
    before = weather_features(weather).loc[:"2019-03-01"]
    pd.testing.assert_frame_equal(before, weather_features(changed).loc[:"2019-03-01"])
    last = before.iloc[-1]
    assert np.isclose(last["degree_days"], 10 * 60)  # March 1 is day 60
    assert np.isclose(last["rain_7d"], 0.7)


def test_usual_day_uses_only_earlier_usable_years():
    starts = pd.DataFrame(
        {
            "site": "A",
            "state": "XX",
            "year": [2010, 2011, 2012, 2013, 2014],
            "onset_day": [80, 90, 100, 10, 200],
            "usable": [True, True, True, False, True],
        }
    )
    result = usual_high_day(starts, starts[["site", "state", "year"]])
    assert result.set_index("year")["usual_day"].to_dict() == {2013: 90, 2014: 90}
