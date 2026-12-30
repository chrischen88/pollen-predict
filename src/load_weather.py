"""Match pollen sites to NOAA GHCN-Daily stations and load their weather.

Run: python -m src.load_weather
"""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.features import WINTER_DAYS, add_past_average, weather_window
from src.load_pollen import RAW_PATH, download, download_pollen, load_pollen

RAW_DIR = RAW_PATH.parent
WEATHER_DIR = RAW_DIR / "weather"
STATIONS_PATH = RAW_DIR.parent / "processed" / "stations.csv"

NOAA_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily"
ZIP_URL = (
    "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/"
    "2020_Gazetteer/2020_Gaz_zcta_national.zip"
)
ELEVATION_URL = "https://epqs.nationalmap.gov/v1/json?x={lon}&y={lat}&units=Feet"

ELEMENTS = ["TMAX", "TMIN", "PRCP"]  # daily high, low and rainfall

# Limits for a good match. These are judgment calls, not tuned values.
MAX_MILES = 30
MAX_ELEVATION_DIFFERENCE_FT = 1000  # air cools roughly 3-5°F per 1,000 feet
MIN_AVERAGE_COVERAGE = 0.9
MIN_WINTER_COVERAGE = 0.8

# Stations chosen by hand where the limits above give a poor answer.
STATION_OVERRIDES = {
    "Draper": "USW00024127",  # Salt Lake City airport; the rule picks one over a mountain
    "Coeur d'Alene": "USC00101956",  # the only close option; winter 2023 is 75% complete
}

# These ZIPs have no mapped area (PO boxes, campuses, a retired ZIP), so use a
# nearby one. Chosen by hand: close enough to find a weather station.
ZIP_REPLACEMENTS = {
    "40536": "40508",  # University of Kentucky, Lexington
    "45422": "45402",  # county offices, Dayton
    "73126": "73102",  # Oklahoma City
    "89154": "89119",  # University of Nevada, Las Vegas
    "89155": "89106",  # Clark County offices, Las Vegas
    "92668": "92868",  # Orange, CA; renumbered
    "93102": "93101",  # Santa Barbara
}


def get_site_locations(pollen):
    """Return latitude and longitude for each site, using its ZIP's center."""
    path = download(ZIP_URL, RAW_DIR / "zip_locations.zip")
    places = pd.read_csv(path, sep="\t", dtype={"GEOID": str})
    places.columns = places.columns.str.strip()  # the last header has extra spaces
    places = places.set_index("GEOID")

    sites = pollen[["site", "state", "zip"]].drop_duplicates().reset_index(drop=True)
    zip5 = sites["zip"].str[:5].replace(ZIP_REPLACEMENTS)  # drops ZIP+4 endings
    sites["lat"] = zip5.map(places["INTPTLAT"])
    sites["lon"] = zip5.map(places["INTPTLONG"])

    missing = sites[sites["lat"].isna()]
    if len(missing):
        raise ValueError(f"No location for these ZIPs:\n{missing}")
    return sites


def get_elevation(site):
    """Return the ground elevation in feet at a site's location, from USGS."""
    url = ELEVATION_URL.format(lat=site["lat"], lon=site["lon"])
    path = download(url, RAW_DIR / "elevation" / f"{site['lat']}_{site['lon']}.json")
    return float(json.loads(path.read_text())["value"])


def miles_between(lat1, lon1, lat2, lon2):
    """Straight-line distance over the Earth's surface (haversine formula)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 3959 * 2 * np.arcsin(np.sqrt(a))


def load_station_list():
    """Return stations that report all three elements, with the years covered."""
    path = download(f"{NOAA_URL}/ghcnd-inventory.txt", RAW_DIR / "ghcnd-inventory.txt")
    inventory = pd.read_csv(
        path, sep=r"\s+", names=["station_id", "lat", "lon", "element", "first", "last"]
    )
    inventory = inventory[inventory["element"].isin(ELEMENTS)]
    stations = inventory.groupby("station_id").agg(
        lat=("lat", "first"),
        lon=("lon", "first"),
        elements=("element", "nunique"),
        first=("first", "max"),  # the year when all three have started
        last=("last", "min"),  # the year when the first of them stops
    )
    stations = stations[stations["elements"] == len(ELEMENTS)].drop(columns="elements")

    path = download(f"{NOAA_URL}/ghcnd-stations.txt", RAW_DIR / "ghcnd-stations.txt")
    names = pd.read_fwf(
        path, colspecs=[(0, 11), (31, 37), (41, 71)], header=None
    )
    names.columns = ["station_id", "elevation_ft", "name"]
    names["elevation_ft"] *= 3.281  # the file uses meters
    return stations.join(names.set_index("station_id")).reset_index()


def load_weather(station_id):
    """Return one row per day for a station: date, tmax_f, tmin_f, rain_in."""
    path = download(
        f"{NOAA_URL}/by_station/{station_id}.csv.gz", WEATHER_DIR / f"{station_id}.csv.gz"
    )
    raw = pd.read_csv(
        path,
        names=["station_id", "date", "element", "value", "m", "quality", "s", "time"],
        usecols=["date", "element", "value", "quality"],
        dtype={"quality": str},
    )
    # A quality flag means the value failed one of NOAA's checks.
    good = raw["quality"].isna() & raw["element"].isin(ELEMENTS)
    raw = raw[good & (raw["date"] >= 20021201)]  # first winter we need

    daily = raw.pivot(index="date", columns="element", values="value")
    daily = daily.reindex(columns=ELEMENTS)
    # Raw values are tenths of a degree C and tenths of a millimeter.
    return pd.DataFrame(
        {
            "date": pd.to_datetime(daily.index.astype(str), format="%Y%m%d"),
            "tmax_f": daily["TMAX"].to_numpy() / 10 * 9 / 5 + 32,
            "tmin_f": daily["TMIN"].to_numpy() / 10 * 9 / 5 + 32,
            "rain_in": daily["PRCP"].to_numpy() / 254,
        }
    )


def winter_coverage(weather, years):
    """Return, for each year, the share of winter days with all three values."""
    complete = weather.dropna()
    return pd.Series(
        {year: len(weather_window(complete, year, "12-01")) / WINTER_DAYS for year in years}
    )


def match_site(site, years, stations):
    """Return the nearest suitable station with good coverage in the given years."""
    miles = miles_between(site["lat"], site["lon"], stations["lat"], stations["lon"])
    climb = stations["elevation_ft"] - site["elevation_ft"]
    nearby = stations.assign(miles=miles, elevation_difference_ft=climb)
    nearby = nearby[
        (nearby["miles"] <= MAX_MILES)
        & (nearby["elevation_difference_ft"].abs() <= MAX_ELEVATION_DIFFERENCE_FT)
        & (nearby["first"] < min(years))  # December is in the year before
        & (nearby["last"] >= max(years))
    ].sort_values("miles")

    override = STATION_OVERRIDES.get(site["site"])
    if override:
        nearby = stations.assign(miles=miles, elevation_difference_ft=climb)
        nearby = nearby[nearby["station_id"] == override]

    match = {"site": site["site"], "state": site["state"]}
    for station in nearby.to_dict("records"):
        # The station list hides gaps, so check the daily data itself.
        coverage = winter_coverage(load_weather(station["station_id"]), years)
        # Check the worst winter too: a good average can hide an empty one.
        good = (
            coverage.mean() >= MIN_AVERAGE_COVERAGE
            and coverage.min() >= MIN_WINTER_COVERAGE
        )
        if good or override:
            return match | {
                "station_id": station["station_id"],
                "station_name": station["name"],
                "miles": round(station["miles"], 1),
                "elevation_difference_ft": round(station["elevation_difference_ft"]),
                "coverage": round(coverage.mean(), 3),
                "worst_winter": round(coverage.min(), 3),
            }
    return match | {"station_id": None}


def match_stations(seasons):
    """Match each site to one station, checking only the winters we will use.

    Each site keeps one station for all years, so a change of station can't
    look like a change in the weather.
    """
    sites = get_site_locations(seasons).to_dict("records")
    stations = load_station_list()
    years = seasons.groupby(["site", "state"])["year"].unique()

    def match(site):
        site_years = years[(site["site"], site["state"])]
        site = site | {"elevation_ft": get_elevation(site)}
        return match_site(site, site_years, stations)

    # Most of the time goes to downloads, so handle a few sites at once.
    with ThreadPoolExecutor(max_workers=6) as pool:
        matches = pd.DataFrame(pool.map(match, sites))

    unmatched = matches[matches["station_id"].isna()]
    if len(unmatched):
        print(f"No good station for {len(unmatched)} sites:")
        print(unmatched[["site", "state"]].to_string(index=False))
    return matches


if __name__ == "__main__":
    seasons = add_past_average(load_pollen(download_pollen()))
    matches = match_stations(seasons)
    STATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    matches.to_csv(STATIONS_PATH, index=False)
    print(f"Matched {matches['station_id'].notna().sum()} of {len(matches)} sites")
    columns = ["miles", "elevation_difference_ft", "coverage", "worst_winter"]
    print(matches[columns].describe().round(2))
