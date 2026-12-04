"""Turn the minute-level PRECON files into one table with a row per house per day.

Input : data/raw/houses/House<N>.csv  and  data/raw/metadata.csv
Output: data/processed/daily.csv

Run from the project folder:  python src/prepare_data.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HOUSES_DIR = ROOT / "data" / "raw" / "houses"
METADATA_FILE = ROOT / "data" / "raw" / "metadata.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "daily.csv"

MINUTES_PER_DAY = 24 * 60
MIN_COVERAGE = 0.90    # a day needs at least 90% of its minute readings
MAX_ZERO_SHARE = 0.50  # more than half the day at exactly 0 kW: treated as not recorded
MIN_DAILY_KWH = 0.5    # below this the home was empty or the meter was not working

# Metadata columns we keep, mapped to shorter names.
HOUSE_FEATURES = {
    "Property_Area_sqft": "area_sqft",
    "No_of_Floors": "floors",
    "Total_No_of_Rooms": "rooms",
    "No_of_People": "people",
    "No_of_ACs": "acs",
    "No_of_Refrigerators": "refrigerators",
    "No_of_Fans": "fans",
}


def daily_totals(csv_file: Path) -> pd.DataFrame:
    """Summarise one house's minute readings into daily energy use."""
    readings = pd.read_csv(csv_file, usecols=["Date_Time", "Usage_kW"], parse_dates=["Date_Time"])
    power = readings.set_index("Date_Time")["Usage_kW"]

    # resample() keeps every calendar day, so "yesterday" always means yesterday.
    by_day = power.resample("D")
    daily = pd.DataFrame({
        "minutes": by_day.count(),
        # Energy (kWh) = average power (kW) x 24 hours.
        "kwh": by_day.mean() * 24,
        "zero_share": power.eq(0).resample("D").mean(),
    })

    daily["valid"] = (
        (daily["minutes"] >= MIN_COVERAGE * MINUTES_PER_DAY)
        & (daily["zero_share"] <= MAX_ZERO_SHARE)
        & (daily["kwh"] >= MIN_DAILY_KWH)
    )
    # Keep invalid days as rows, but blank their value so models never learn from it.
    daily.loc[~daily["valid"], "kwh"] = float("nan")

    daily.insert(0, "house", int(csv_file.stem.removeprefix("House")))
    return daily.rename_axis("date").reset_index()


def house_details() -> pd.DataFrame:
    """Read the household metadata and keep the columns we use."""
    metadata = pd.read_csv(METADATA_FILE)
    metadata["house"] = metadata["Website Name"].str.extract(r"(\d+)", expand=False).astype(int)
    return metadata[["house", *HOUSE_FEATURES]].rename(columns=HOUSE_FEATURES)


def main() -> None:
    files = sorted(HOUSES_DIR.glob("House*.csv"))
    if not files:
        raise SystemExit(f"No house files found in {HOUSES_DIR}")

    daily = pd.concat([daily_totals(f) for f in files], ignore_index=True)
    table = daily.merge(house_details(), on="house", how="left", validate="many_to_one")
    table = table.sort_values(["house", "date"])

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_FILE, index=False, float_format="%.4f")

    print(f"Houses: {table['house'].nunique()}")
    print(f"Days: {len(table)}  valid: {table['valid'].sum()}  invalid: {(~table['valid']).sum()}")
    print(f"Dates: {table['date'].min():%Y-%m-%d} to {table['date'].max():%Y-%m-%d}")
    print(table["kwh"].describe().round(2).to_string())
    print("Missing house details:", int(table[list(HOUSE_FEATURES.values())].isna().sum().sum()))
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
