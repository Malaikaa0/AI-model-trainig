"""Download daily temperatures for Lahore from the Open-Meteo historical archive.

Source : https://open-meteo.com/en/docs/historical-weather-api  (data licence: CC BY 4.0)
Output : data/external/weather.csv

Run from the project folder:  python src/get_weather.py
"""
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILE = ROOT / "data" / "external" / "weather.csv"
API = "https://archive-api.open-meteo.com/v1/archive"

QUERY = {
    "latitude": 31.52,   # Lahore city
    "longitude": 74.35,
    "start_date": "2018-01-01",
    "end_date": "2019-05-31",
    "daily": "temperature_2m_mean,temperature_2m_max",
    "timezone": "Asia/Karachi",
}


def main() -> None:
    with urlopen(f"{API}?{urlencode(QUERY)}", timeout=60) as response:
        daily = json.load(response)["daily"]

    weather = pd.DataFrame({
        "date": daily["time"],
        "temp_mean": daily["temperature_2m_mean"],
        "temp_max": daily["temperature_2m_max"],
    })
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    weather.to_csv(OUTPUT_FILE, index=False)
    print(f"Days: {len(weather)}  missing values: {int(weather.isna().sum().sum())}")
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
