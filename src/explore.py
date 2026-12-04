"""Draw the exploration charts used in the report.

Charts use only data before the test period, so that decisions made from them
are not influenced by the days we later test on.

Run from the project folder:  python src/explore.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to files without opening windows
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAILY_FILE = ROOT / "data" / "processed" / "daily.csv"
FIGURES_DIR = ROOT / "report" / "figures"
TEST_START = "2019-04-01"


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / name, dpi=150)
    plt.close()


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    daily = pd.read_csv(DAILY_FILE, parse_dates=["date"])
    seen = daily[(daily["date"] < TEST_START) & daily["valid"]]

    plt.figure(figsize=(8, 4))
    plt.hist(seen["kwh"], bins=60)
    plt.xlabel("Daily use (kWh)")
    plt.ylabel("House-days")
    plt.title("Most house-days use little; a few use a lot")
    save("1_distribution.png")

    monthly = seen.groupby(seen["date"].dt.to_period("M"))["kwh"].median()
    monthly = monthly[monthly.index >= "2018-06"]  # before June only one house has data
    plt.figure(figsize=(8, 4))
    plt.bar(monthly.index.strftime("%b %Y"), monthly.values)
    plt.xticks(rotation=45)
    plt.ylabel("Median daily use (kWh)")
    plt.title("Use by month")
    save("2_by_month.png")

    weekday = seen.groupby(seen["date"].dt.dayofweek)["kwh"].median()
    plt.figure(figsize=(8, 4))
    plt.bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], weekday.values)
    plt.ylabel("Median daily use (kWh)")
    plt.title("Use by weekday")
    save("3_by_weekday.png")

    houses = seen.groupby("house").agg(kwh=("kwh", "mean"), acs=("acs", "first"))
    plt.figure(figsize=(8, 4))
    plt.scatter(houses["acs"], houses["kwh"])
    plt.xlabel("Air conditioners in the house")
    plt.ylabel("Average daily use (kWh)")
    plt.title("Use against number of ACs (one dot per house)")
    save("4_by_acs.png")

    # How closely does each day follow the day before, within the same house?
    ordered = daily[daily["date"] < TEST_START].sort_values(["house", "date"])
    yesterday = ordered.groupby("house")["kwh"].shift(1)

    print("Median kWh by month:\n" + monthly.round(2).to_string())
    print("\nMedian kWh by weekday (Mon=0):\n" + weekday.round(2).to_string())
    print(f"\nCorrelation with yesterday: {ordered['kwh'].corr(yesterday):.3f}")
    print(f"Correlation of house average with ACs: {houses['kwh'].corr(houses['acs']):.3f}")
    print(f"Saved charts to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
