"""Checks that the data pipeline and the app behave as intended.

Run from the project folder, after training:  python tests/test_project.py
"""
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import (DAILY_FILE, FEATURES, WEATHER_FILE, add_calendar, add_history,  # noqa: E402
                      add_weather, build_table)

APP = str(ROOT / "app.py")


def load():
    daily = pd.read_csv(DAILY_FILE, parse_dates=["date"])
    weather = pd.read_csv(WEATHER_FILE, parse_dates=["date"])
    return daily, weather, build_table(daily, weather)


def test_no_future_values(daily, table):
    """lag1, lag2 and lag7 must equal the use recorded 1, 2 and 7 days earlier."""
    recorded = daily.set_index(["house", "date"])["kwh"]
    sample = table.sample(500, random_state=0)
    for column, days_back in [("lag1", 1), ("lag2", 2), ("lag7", 7)]:
        for row in sample.itertuples():
            expected = recorded[(row.house, row.date - pd.Timedelta(days=days_back))]
            assert abs(getattr(row, column) - expected) < 1e-6, (column, row.house, row.date)


def test_app_inputs_match_training(daily, weather, table):
    """Building inputs from 7 days (as the app does) must give the training values."""
    checked = 0
    for row in table.sample(300, random_state=1).itertuples():
        week_before = row.date - pd.Timedelta(days=7)
        days = daily[(daily["house"] == row.house)
                     & daily["date"].between(week_before, row.date)].copy()
        if len(days) != 8 or days["kwh"].iloc[:7].isna().any():
            continue
        days.loc[days["date"] == row.date, "kwh"] = float("nan")  # unknown when predicting
        nearby = weather[weather["date"].between(week_before, row.date)]
        built = add_weather(add_calendar(add_history(days)), nearby).tail(1)
        difference = built[FEATURES].to_numpy()[0] - table.loc[row.Index, FEATURES].to_numpy(float)
        assert abs(difference).max() < 1e-6, (row.house, row.date)
        checked += 1
    assert checked > 200


def test_app_every_house():
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    for house in sorted(load()[2].query("date >= '2019-04-01'")["house"].unique()):
        app.selectbox(key="house").set_value(house).run()
        # predicted, 7-day average, actual
        assert not app.exception and len(app.metric) == 3, house


def predict_own_home(app, past_kwh, mean_temp, max_temp):
    for i in range(7):
        app.number_input(key=f"past_{i}").set_value(past_kwh)
    app.number_input(key="previous_mean").set_value(mean_temp)
    app.number_input(key="target_mean").set_value(mean_temp)
    app.number_input(key="target_max").set_value(max_temp)
    app.button[0].click().run()
    assert not app.exception
    # The typed-readings tab comes after the 3 cards of the first tab.
    return float(app.metric[3].value.split()[0])


def test_app_own_readings():
    app = AppTest.from_file(APP, default_timeout=120).run()
    low = predict_own_home(app, 5.0, 15.0, 22.0)
    high = predict_own_home(app, 30.0, 32.0, 40.0)
    print(f"    steady 5 kWh -> {low}, steady 30 kWh -> {high}")
    assert 2 < low < 10 and 20 < high < 40

    app.number_input(key="target_mean").set_value(35.0)  # mean above the maximum
    app.number_input(key="target_max").set_value(20.0)
    app.button[0].click().run()
    assert app.error, "impossible temperatures should be rejected"


if __name__ == "__main__":
    daily, weather, table = load()
    for name, test, args in [
        ("no future values in inputs", test_no_future_values, (daily, table)),
        ("app inputs match training inputs", test_app_inputs_match_training, (daily, weather, table)),
        ("app works for every house", test_app_every_house, ()),
        ("app handles typed readings", test_app_own_readings, ()),
    ]:
        test(*args)
        print(f"PASS  {name}")
