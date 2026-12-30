"""Tests use small made-up inputs, so they need no downloads."""

import gzip

import pandas as pd
import pytest

from src import load_weather as lw


def test_load_weather_converts_units_and_drops_flagged_values(tmp_path, monkeypatch):
    monkeypatch.setattr(lw, "WEATHER_DIR", tmp_path)
    lines = [
        "TEST,20200101,TMAX,100,,,W,2400",  # 10.0 C is 50 F
        "TEST,20200101,TMIN,0,,,W,2400",  # 0 C is 32 F
        "TEST,20200101,PRCP,254,,,W,2400",  # 25.4 mm is 1 inch
        "TEST,20200102,TMAX,900,,X,W,2400",  # failed a quality check
        "TEST,20200102,TMIN,-100,,,W,2400",  # -10 C is 14 F
    ]
    with gzip.open(tmp_path / "TEST.csv.gz", "wt") as file:
        file.write("\n".join(lines))

    first, second = lw.load_weather("TEST").to_dict("records")
    assert first["date"] == pd.Timestamp("2020-01-01")
    assert (first["tmax_f"], first["tmin_f"], first["rain_in"]) == (50, 32, 1)
    assert pd.isna(second["tmax_f"]) and pd.isna(second["rain_in"])
    assert second["tmin_f"] == 14


def test_miles_between_new_york_and_los_angeles():
    assert lw.miles_between(40.71, -74.01, 34.05, -118.24) == pytest.approx(2446, abs=10)


def test_match_site_skips_gaps_and_wrong_elevation(monkeypatch):
    dates = pd.date_range("2018-12-01", "2020-02-15")
    full = pd.DataFrame({"date": dates, "tmax_f": 50.0, "tmin_f": 30.0, "rain_in": 0.0})
    # GAPS has a perfect 2019 winter but nothing for the 2020 winter.
    weather = {"GAPS": full[full["date"] < "2019-12-01"], "MOUNTAIN": full, "GOOD": full}
    monkeypatch.setattr(lw, "load_weather", weather.get)
    monkeypatch.setattr(lw, "MIN_AVERAGE_COVERAGE", 0.5)  # GAPS passes this check
    stations = pd.DataFrame(
        {
            "station_id": ["GOOD", "GAPS", "MOUNTAIN"],
            "name": ["GOOD", "GAPS", "MOUNTAIN"],
            "lat": [40.3, 40.2, 40.1],
            "lon": -75.0,
            "elevation_ft": [100.0, 100.0, 5000.0],
            "first": 2000,
            "last": 2024,
        }
    )
    site = {"site": "A", "state": "XX", "lat": 40.0, "lon": -75.0, "elevation_ft": 0.0}
    match = lw.match_site(site, [2019, 2020], stations)
    assert match["station_id"] == "GOOD"
    assert match["worst_winter"] == 1
