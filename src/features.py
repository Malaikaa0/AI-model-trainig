"""Build the model inputs. The Streamlit app reuses these functions, so that
training and prediction always calculate the inputs in the same way.

To predict day D we only use information known before D starts:
the previous 7 days of use, the calendar date of D, fixed house details and the
temperature expected on D. In real use that temperature is a forecast; in training
and testing we use the recorded temperature, which is optimistic.

Run from the project folder:  python src/features.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAILY_FILE = ROOT / "data" / "processed" / "daily.csv"
WEATHER_FILE = ROOT / "data" / "external" / "weather.csv"
FEATURES_FILE = ROOT / "data" / "processed" / "features.csv"

MIN_VALID_IN_WEEK = 5  # of the previous 7 days

HISTORY_FEATURES = ["lag1", "lag2", "lag7", "mean7", "std7", "min7", "max7"]
CALENDAR_FEATURES = ["weekday", "is_weekend", "month"]
HOUSE_FEATURES = ["area_sqft", "floors", "rooms", "people", "acs", "refrigerators", "fans"]
WEATHER_FEATURES = ["temp_mean", "temp_max", "temp_change"]
BASE_FEATURES = HISTORY_FEATURES + CALENDAR_FEATURES + HOUSE_FEATURES
FEATURES = BASE_FEATURES + WEATHER_FEATURES
TARGET = "kwh"


def add_history(house_days: pd.DataFrame) -> pd.DataFrame:
    """Add past-use inputs to one house's days (one row per calendar day, in order)."""
    out = house_days.copy()
    past = out[TARGET].shift(1)  # shift first, so a day never sees its own value
    week = past.rolling(7, min_periods=MIN_VALID_IN_WEEK)

    out["lag1"] = past                  # yesterday
    out["lag2"] = out[TARGET].shift(2)  # two days ago
    out["lag7"] = out[TARGET].shift(7)  # same weekday last week
    out["mean7"] = week.mean()
    out["std7"] = week.std()
    out["min7"] = week.min()
    out["max7"] = week.max()
    return out


def add_calendar(days: pd.DataFrame) -> pd.DataFrame:
    """Add inputs that come from the date being predicted."""
    out = days.copy()
    out["weekday"] = out["date"].dt.dayofweek  # Monday = 0
    out["is_weekend"] = (out["weekday"] >= 5).astype(int)
    out["month"] = out["date"].dt.month
    return out


def add_weather(days: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Add the temperature of the day being predicted and its change from the day before.

    `weather` has one row per calendar day, in order: date, temp_mean, temp_max.
    """
    weather = weather.copy()
    weather["temp_change"] = weather["temp_mean"].diff()
    return days.merge(weather[["date", *WEATHER_FEATURES]], on="date", how="left")


def build_table(daily: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Create the training table from the cleaned daily data."""
    daily = daily.sort_values(["house", "date"])
    # History is calculated house by house, so one home's use never leaks into another's.
    with_history = pd.concat(
        [add_history(days) for _, days in daily.groupby("house")], ignore_index=True
    )
    table = add_weather(add_calendar(with_history), weather)
    table = table.dropna(subset=[TARGET, *FEATURES])
    return table[["house", "date", TARGET, *FEATURES]]


def main() -> None:
    daily = pd.read_csv(DAILY_FILE, parse_dates=["date"])
    weather = pd.read_csv(WEATHER_FILE, parse_dates=["date"])
    table = build_table(daily, weather)
    table.to_csv(FEATURES_FILE, index=False, float_format="%.4f")
    print(f"Rows: {len(table)}  houses: {table['house'].nunique()}  inputs: {len(FEATURES)}")
    print(f"Saved {FEATURES_FILE}")


if __name__ == "__main__":
    main()
