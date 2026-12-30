"""Find the first high-pollen day of each season from CDC's daily counts.

Run: python -m src.load_daily
"""

import pandas as pd

from src.features import GROUP, add_past_average
from src.load_pollen import RAW_PATH, download

DAILY_URL = "https://data.cdc.gov/api/v3/views/435k-2whj/export.csv?accessType=DOWNLOAD"
DAILY_PATH = RAW_PATH.with_name("daily_pollen.csv")
STARTS_PATH = RAW_PATH.parents[1] / "processed" / "high_pollen_starts.csv"

# Where the "High" category begins, in grains per cubic meter.
HIGH_COUNT = {"GroupedTrees": 90, "GroupedWeeds": 50}

# A lower count must be seen this soon before the first high day. Otherwise we
# only know when someone looked, not when pollen became high.
MAX_GAP_DAYS = 7


def load_daily(path=DAILY_PATH):
    """Return one row per site, pollen type and day that was counted."""
    raw = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    daily = pd.DataFrame(
        {
            "site": raw["POLLEN_SITE"],
            "state": raw["STATE"],
            "pollen_type": raw["POLLEN_TYPE"],
            "date": pd.to_datetime(raw["DATE"], format="%Y %b %d %I:%M:%S %p"),
            "count": pd.to_numeric(raw["POLLEN_COUNT"].str.replace(",", "")),
        }
    )
    daily["year"] = daily["date"].dt.year
    return daily.sort_values(GROUP + ["date"]).reset_index(drop=True)


def find_high_starts(daily, high_count=HIGH_COUNT, max_gap_days=MAX_GAP_DAYS):
    """Return each season's first high day and whether we can trust it.

    Seasons that never reach a high count are left out.
    """
    season = GROUP + ["year"]
    daily = daily.sort_values(season + ["date"])
    # Days since the previous count that year; missing for the first count.
    gap = daily.groupby(season)["date"].diff().dt.days
    daily = daily.assign(gap_days=gap, onset_day=daily["date"].dt.day_of_year)

    is_high = daily["count"] >= daily["pollen_type"].map(high_count)
    starts = daily[is_high].drop_duplicates(season)  # keeps the first high day
    # Any earlier count was below high, so a short gap means we saw the change.
    starts = starts.assign(usable=starts["gap_days"] <= max_gap_days)
    return starts[season + ["onset_day", "gap_days", "usable"]].reset_index(drop=True)


if __name__ == "__main__":
    starts = find_high_starts(load_daily(download(DAILY_URL, DAILY_PATH)))
    STARTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    starts.to_csv(STARTS_PATH, index=False)
    seasons = add_past_average(starts[starts["usable"]])
    for pollen_type, group in starts.groupby("pollen_type"):
        ready = seasons[seasons["pollen_type"] == pollen_type]
        print(
            f"{pollen_type}: {len(group)} seasons reach high, "
            f"{group['usable'].sum()} usable, {len(ready)} with enough history "
            f"({(ready['year'] <= 2019).sum()} through 2019, "
            f"{(ready['year'] > 2019).sum()} after)"
        )
