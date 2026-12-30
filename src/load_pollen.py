"""Download and clean the CDC pollen data. Run: python -m src.load_pollen"""

from pathlib import Path
from urllib.request import urlopen
from uuid import uuid4

import pandas as pd

URL = "https://data.cdc.gov/api/v3/views/rq2k-zaqh/export.csv?accessType=DOWNLOAD"
RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "pollen.csv"

# Only these columns are kept. Peak, end, length, pollen amounts and MPS_OBS
# are not known on February 15, so dropping them here prevents leakage.
COLUMNS = {
    "POLLEN_SITE": "site",
    "STATE": "state",
    "ZIP": "zip",
    "POLLEN_TYPE": "pollen_type",
    "YEAR": "year",
    "MPS_ONSET_DAY365": "onset_day",
}


def download(url, path):
    """Download a file unless it already exists."""
    if not path.exists():
        with urlopen(url, timeout=90) as response:
            content = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write under a temporary name first, so a crash can't leave half a file.
        temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
        temporary.write_bytes(content)
        temporary.replace(path)
    return path


def download_pollen(path=RAW_PATH):
    """Download the CDC pollen CSV."""
    return download(URL, path)


def load_pollen(path=RAW_PATH):
    """Return one clean row per site, pollen type and year with a known start."""
    # Read as text first: years look like "2,003" and ZIPs like "'12211".
    raw = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    df = raw[list(COLUMNS)].rename(columns=COLUMNS)
    df["year"] = df["year"].str.replace(",", "").astype(int)
    df["zip"] = df["zip"].str.lstrip("'")  # stays text to keep leading zeros
    df["onset_day"] = pd.to_numeric(df["onset_day"])  # pandas reads "NA" as missing
    return df.dropna(subset=["onset_day"]).reset_index(drop=True)


if __name__ == "__main__":
    pollen = load_pollen(download_pollen())
    print(f"{len(pollen)} seasons with a start date, {pollen['site'].nunique()} sites")
    print(pollen.head())
