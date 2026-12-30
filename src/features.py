"""Build the prediction target and features, using nothing after February 15."""

import pandas as pd

CUTOFF_DAY = 46  # February 15 is day 46 in every year, including leap years
WINTER_DAYS = 77  # December 1 to February 15
FREEZING_F = 32
GROUP = ["site", "state", "pollen_type"]


def add_past_average(pollen, min_seasons=3):
    """Drop early seasons, then add each season's past average and target."""
    # Drop early seasons first so the average describes the same kind of
    # season we predict. Including them would make normal seasons look late.
    df = pollen[pollen["onset_day"] > CUTOFF_DAY].sort_values(GROUP + ["year"]).copy()

    # shift(1) moves the average down a row, so a season never sees itself.
    onsets = df.groupby(GROUP)["onset_day"]
    df["past_avg_onset"] = onsets.transform(lambda s: s.expanding().mean().shift(1))
    df["past_seasons"] = onsets.cumcount()

    # Target in days: negative means early, positive means late.
    df["days_from_avg"] = df["onset_day"] - df["past_avg_onset"]
    return df[df["past_seasons"] >= min_seasons].reset_index(drop=True)


def weather_window(weather, year, start):
    """Return weather from start (such as "01-01") through February 15.

    Every weather feature must get its data here, so the cutoff is in one place.
    """
    # December belongs to the calendar year before the pollen season.
    start_year = year - 1 if start.startswith("12") else year
    first = pd.Timestamp(f"{start_year}-{start}")
    after_last = pd.Timestamp(f"{year}-02-16")
    return weather[(weather["date"] >= first) & (weather["date"] < after_last)]


def scaled_total(daily, window_days):
    """Add up daily values, filling gaps with the average of the days present.

    A plain sum would be too low whenever days are missing. With no data at
    all, the result is missing.
    """
    return daily.mean() * window_days


def growing_degree_days(weather, year, base_f=40):
    """Add up daily warmth above base_f from January 1 to February 15."""
    days = weather_window(weather, year, "01-01")
    daily_mean = (days["tmax_f"] + days["tmin_f"]) / 2
    # Cold days count as 0 rather than canceling out warm days.
    return scaled_total((daily_mean - base_f).clip(lower=0), CUTOFF_DAY)


def average_temperature(weather, year):
    """Average daily temperature in °F, December 1 to February 15."""
    days = weather_window(weather, year, "12-01")
    return ((days["tmax_f"] + days["tmin_f"]) / 2).mean()


def total_rainfall(weather, year):
    """Total rainfall in inches, December 1 to February 15."""
    days = weather_window(weather, year, "12-01")
    return scaled_total(days["rain_in"], WINTER_DAYS)


def days_since_freeze(weather, year):
    """Days from the most recent low at or below 32°F to February 15."""
    days = weather_window(weather, year, "12-01").dropna(subset=["tmin_f"])
    if days.empty:
        return float("nan")
    freezes = days.loc[days["tmin_f"] <= FREEZING_F, "date"]
    if freezes.empty:
        # No freeze since December 1. Use one day more than the longest
        # possible count, so the value still means "a long time ago".
        return WINTER_DAYS
    return (pd.Timestamp(f"{year}-02-15") - freezes.max()).days


def build_features(seasons, stations, weather_by_station, base_f=40):
    """Return one row per season with its target and all features."""
    # validate stops the merge from silently duplicating seasons.
    df = seasons.merge(
        stations[["site", "state", "station_id"]],
        on=["site", "state"],
        how="left",
        validate="many_to_one",
    )
    unmatched = df["station_id"].isna()
    if unmatched.any():
        print(f"Dropping {unmatched.sum()} seasons at sites without a station")
        df = df[~unmatched].reset_index(drop=True)

    rows = []
    for station_id, year in zip(df["station_id"], df["year"]):
        weather = weather_by_station[station_id]
        rows.append(
            {
                "avg_temp_f": average_temperature(weather, year),
                "total_rain_in": total_rainfall(weather, year),
                "days_since_freeze": days_since_freeze(weather, year),
                "growing_degree_days": growing_degree_days(weather, year, base_f),
            }
        )
    return df.join(pd.DataFrame(rows))


if __name__ == "__main__":
    # Imported here because load_weather itself imports from this file.
    from src.load_pollen import download_pollen, load_pollen
    from src.load_weather import STATIONS_PATH, load_weather

    if not STATIONS_PATH.exists():
        raise SystemExit("Run python -m src.load_weather first to match stations.")
    seasons = add_past_average(load_pollen(download_pollen()))
    stations = pd.read_csv(STATIONS_PATH)
    weather = {i: load_weather(i) for i in stations["station_id"].dropna().unique()}

    features = build_features(seasons, stations, weather)
    path = STATIONS_PATH.with_name("features.csv")
    features.to_csv(path, index=False)
    print(f"Saved {len(features)} seasons to {path}")
    print(f"Missing values: {features.isna().sum().sum()}")
