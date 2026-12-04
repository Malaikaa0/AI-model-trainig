"""Streamlit app: predict a home's electricity use for the next day.

Run from the project folder:  streamlit run app.py
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# The same functions that built the training data build the app's inputs.
from features import (DAILY_FILE, HOUSE_FEATURES, WEATHER_FILE, add_calendar,  # noqa: E402
                      add_history, add_weather, build_table)
from style import BERRY, CSS, HERO, LAVENDER, MINT, PLUM, mood_card  # noqa: E402

MODEL_FILE = ROOT / "models" / "model.joblib"
REPORT_DIR = ROOT / "report"
TEST_START = pd.Timestamp("2019-04-01")  # days the final score was measured on
ALERT_SHARE = 0.15                       # "busier day" when 15% above the recent average

COLOURS = {"Recorded": "#CDBDF2", "Predicted": BERRY, "Actual": MINT}

# Plain-language names for the model's inputs, used on the performance page.
INPUT_NAMES = {
    "lag1": "Yesterday's units", "lag2": "Units two days ago", "lag7": "Same day last week",
    "mean7": "7-day average", "std7": "How much the week varied", "min7": "Lowest day of the week",
    "max7": "Highest day of the week", "temp_mean": "Average temperature",
    "temp_max": "Maximum temperature", "temp_change": "Change in temperature",
    "weekday": "Day of the week", "is_weekend": "Weekend or not", "month": "Month",
    "area_sqft": "House area", "floors": "Floors", "rooms": "Rooms", "people": "People",
    "acs": "Air conditioners", "refrigerators": "Refrigerators", "fans": "Fans",
}


@st.cache_resource
def load_model() -> dict:
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_data():
    daily = pd.read_csv(DAILY_FILE, parse_dates=["date"])
    weather = pd.read_csv(WEATHER_FILE, parse_dates=["date"])
    table = build_table(daily, weather)
    return daily, table[table["date"] >= TEST_START]


def styled(chart: alt.Chart) -> alt.Chart:
    """Give every chart the same fonts and soft grid."""
    return (chart.configure_view(strokeWidth=0)
            .configure_axis(labelColor=PLUM, titleColor=PLUM, gridColor="#F6DDE9",
                            domainColor="#E9C3D6", labelFontSize=12, titleFontSize=13)
            .configure_legend(labelColor=PLUM, labelFontSize=13))


def usage_chart(history: pd.DataFrame, target_date: pd.Timestamp, predicted: float,
                actual: float | None) -> alt.Chart:
    """Bars for the previous 7 days, then the prediction (and the real value if known)."""
    bars = history[["date", "kwh"]].assign(series="Recorded")
    extra = [{"date": target_date, "kwh": predicted, "series": "Predicted"}]
    if actual is not None:
        extra.append({"date": target_date, "kwh": actual, "series": "Actual"})
    data = pd.concat([bars, pd.DataFrame(extra)], ignore_index=True).dropna(subset=["kwh"])
    data["day"] = data["date"].dt.strftime("%a %d")
    day_order = list(dict.fromkeys(data.sort_values("date")["day"]))

    chart = (
        alt.Chart(data)
        .mark_bar(cornerRadiusTopLeft=10, cornerRadiusTopRight=10)
        .encode(
            x=alt.X("day:N", sort=day_order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("series:N", sort=list(COLOURS)),
            y=alt.Y("kwh:Q", title="Units (kWh)"),
            color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=list(COLOURS), range=list(COLOURS.values()))),
            tooltip=[alt.Tooltip("day:N", title="Day"), alt.Tooltip("series:N", title="Type"),
                     alt.Tooltip("kwh:Q", title="Units", format=".1f")],
        )
        .properties(height=300)
    )
    return styled(chart)


def mood_for(predicted: float, average: float) -> str:
    change = predicted - average
    if change > ALERT_SHARE * average:
        return "high"
    if change < -ALERT_SHARE * average:
        return "low"
    return "same"


def show_result(predicted: float, history: pd.DataFrame, target_date: pd.Timestamp,
                test_mae: float, actual: float | None = None) -> str:
    """Present the prediction next to recent use, in plain language."""
    average = history["kwh"].mean()
    mood = mood_for(predicted, average)
    st.html(mood_card(mood))

    columns = st.columns(3 if actual is not None else 2)
    columns[0].metric(f"Expected on {target_date:%d %b %Y}", f"{predicted:.1f} units",
                      delta=f"{predicted - average:+.1f} vs your average", delta_color="inverse",
                      border=True)
    columns[1].metric("Your 7-day average", f"{average:.1f} units", border=True)
    if actual is not None:
        columns[2].metric("What really happened", f"{actual:.1f} units", border=True)

    st.altair_chart(usage_chart(history, target_date, predicted, actual), width="stretch", theme=None)

    note = f"1 unit = 1 kWh. On April and May 2019 the forecast was off by {test_mae:.1f} units on average."
    if actual is not None:
        note = f"This day it was off by {abs(predicted - actual):.1f} units. " + note
    st.caption(note)
    return mood


def dataset_tab(bundle: dict) -> None:
    st.markdown("#### :primary[:material/location_city:] Pick a real Lahore home")
    st.write("These April and May 2019 days are new to the model, so you can check its guess "
             "against what actually happened.")
    daily, table = load_data()

    with st.container(border=True):
        left, right = st.columns(2)
        house = left.selectbox("Home", sorted(table["house"].unique()), key="house",
                               format_func=lambda h: f"House {h}")
        house_rows = table[table["house"] == house]
        target_date = right.selectbox("Day to predict", house_rows["date"], key="day",
                                      format_func=lambda d: f"{d:%a %d %b %Y}")

        row = house_rows[house_rows["date"] == target_date]
        house_days = daily[daily["house"] == house]
        details = house_days.iloc[0]
        st.caption(f":material/square_foot: {details['area_sqft']:,.0f} sq ft  ·  :material/group: {details['people']:.0f} people  ·  "
                   f":material/ac_unit: {details['acs']:.0f} ACs  ·  :material/mode_fan: {details['fans']:.0f} fans  ·  "
                   f":material/thermostat: {row['temp_mean'].iloc[0]:.0f} °C average, {row['temp_max'].iloc[0]:.0f} °C max")

    history = house_days[(house_days["date"] < target_date)
                         & (house_days["date"] >= target_date - pd.Timedelta(days=7))]
    predicted = bundle["model"].predict(row[bundle["features"]])[0]
    show_result(predicted, history, target_date, bundle["test_mae"], actual=row["kwh"].iloc[0])


def own_home_tab(bundle: dict) -> None:
    st.markdown("#### :primary[:material/favorite:] Your turn")
    st.write("Read your meter at the same time every day. The difference between two readings "
             "is the units used that day.")
    with st.form("own_home"):
        target_date = pd.Timestamp(st.date_input("Which day do you want to predict?",
                                                 date.today() + timedelta(days=1)))

        st.markdown("##### :primary[:material/bolt:] Step 1: units used on the last 7 days")
        usage = []
        columns = st.columns(4) + st.columns(4)
        for i in range(7):
            day = target_date - timedelta(days=7 - i)
            usage.append(columns[i].number_input(f"{day:%a %d %b}", min_value=0.5, max_value=200.0,
                                                 value=15.0, step=0.5, key=f"past_{i}"))

        st.markdown("##### :primary[:material/partly_cloudy_day:] Step 2: the weather (°C)")
        t1, t2, t3 = st.columns(3)
        previous_mean = t1.number_input("Average, the day before", -5.0, 45.0, 25.0, 0.5, key="previous_mean")
        target_mean = t2.number_input("Forecast average", -5.0, 45.0, 25.0, 0.5, key="target_mean")
        target_max = t3.number_input("Forecast maximum", -5.0, 52.0, 32.0, 0.5, key="target_max")

        st.markdown("##### :primary[:material/cottage:] Step 3: your home")
        h = st.columns(4)
        home = {
            "area_sqft": h[0].number_input("Area (sq ft)", 500, 35000, 2700, 100,
                                           help="1 marla is about 225 to 272 sq ft"),
            "floors": h[1].number_input("Floors", 1, 3, 2),
            "rooms": h[2].number_input("Rooms", 2, 15, 7),
            "people": h[3].number_input("People", 1, 25, 6),
            "acs": h[0].number_input("Air conditioners", 1, 11, 4),
            "refrigerators": h[1].number_input("Fridges", 0, 5, 2),
            "fans": h[2].number_input("Fans", 0, 25, 9),
        }
        submitted = st.form_submit_button("Show my forecast", icon=":material/auto_awesome:", type="primary",
                                          width="stretch")

    if not submitted:
        return
    if target_max < target_mean:
        st.error("The maximum temperature is lower than the average. Please check those two numbers.")
        return

    # Eight rows: the 7 past days, then the day to predict (its use is unknown).
    dates = pd.date_range(end=target_date, periods=8)
    days = pd.DataFrame({"date": dates, "kwh": [*usage, float("nan")]})
    for name in HOUSE_FEATURES:
        days[name] = home[name]
    # Only the last two temperatures affect the inputs.
    weather = pd.DataFrame({
        "date": dates,
        "temp_mean": [previous_mean] * 7 + [target_mean],
        "temp_max": [target_max] * 8,
    })
    row = add_weather(add_calendar(add_history(days)), weather).tail(1)

    predicted = bundle["model"].predict(row[bundle["features"]])[0]
    if show_result(predicted, days.iloc[:7], target_date, bundle["test_mae"]) == "low":
        st.balloons()  # a small celebration for a lighter day


def performance_tab(bundle: dict) -> None:
    st.markdown("#### :primary[:material/monitoring:] How good is the forecast?")
    _, table = load_data()
    predicted = bundle["model"].predict(table[bundle["features"]])
    error = (table["kwh"] - predicted).abs()
    baseline = (table["kwh"] - table["lag1"]).abs()

    cards = st.columns(3)
    cards[0].markdown(f":material/target: **Typical miss**\n\n### {error.median():.1f} units\n"
                      "Half of all days are closer than this.")
    cards[1].markdown(f":material/straighten: **Average miss**\n\n### {error.mean():.1f} units\n"
                      f"Simply copying yesterday misses by {baseline.mean():.1f}.")
    cards[2].markdown(f":material/check_circle: **Close calls**\n\n### {(error <= 0.2 * table['kwh']).mean():.0%}\n"
                      "of days are within 20% of the real value.")

    st.markdown("##### Prediction against reality")
    points = pd.DataFrame({"Actual": table["kwh"], "Predicted": predicted})
    top = float(points.max().max())
    dots = alt.Chart(points).mark_circle(size=34, opacity=0.35, color=BERRY).encode(
        x=alt.X("Actual:Q", title="What really happened (units)"),
        y=alt.Y("Predicted:Q", title="What the model said (units)"),
        tooltip=[alt.Tooltip("Actual:Q", format=".1f"), alt.Tooltip("Predicted:Q", format=".1f")])
    line = alt.Chart(pd.DataFrame({"v": [0, top]})).mark_line(color=PLUM, strokeDash=[6, 4]).encode(x="v:Q", y="v:Q")
    st.altair_chart(styled((dots + line).properties(height=340)), width="stretch", theme=None)
    st.caption("The closer a dot is to the dashed line, the better the forecast.")

    st.markdown("##### What the model pays most attention to")
    importance = pd.read_csv(REPORT_DIR / "importance.csv").head(6)
    importance["Input"] = importance["input"].map(INPUT_NAMES)
    bars = alt.Chart(importance).mark_bar(cornerRadiusEnd=10, color=LAVENDER).encode(
        x=alt.X("error_increase:Q", title="How much worse it gets without this (units)"),
        y=alt.Y("Input:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        tooltip=["Input:N", alt.Tooltip("error_increase:Q", title="Units", format=".2f")])
    st.altair_chart(styled(bars.properties(height=240)), width="stretch", theme=None)

    with st.expander("See every model we compared"):
        results = pd.read_csv(REPORT_DIR / "results.csv")
        split = st.segmented_control(
            "Period", ["test", "validation"], default="test", key="split",
            format_func={"test": "Test: Apr-May 2019", "validation": "Validation: Feb-Mar 2019"}.get) or "test"
        st.dataframe(results[results["split"] == split].drop(columns="split"), hide_index=True, width="stretch")
        st.caption("MAE and RMSE are errors in units (lower is better). R² closer to 1 is better.")
    st.caption("On low-use days, copying yesterday is slightly more accurate than the model.")


def about_tab(bundle: dict) -> None:
    st.markdown("#### :primary[:material/local_florist:] About this project")
    st.markdown(
        f"""
Made by **Malaika** and **Mohammad Ahmad** (SE-A) for AI2002 Artificial Intelligence.

**How it works:** your last 7 days, the date, your home and the weather go into a
{bundle['name'].lower()}, which estimates tomorrow's units.

**Where the data comes from**
- [PRECON](https://web.lums.edu.pk/~eig/precon.html), Energy Informatics Group, LUMS: 41 Lahore homes, mainly June 2018 to May 2019
- [Open-Meteo](https://open-meteo.com/) historical weather (CC BY 4.0)

**Please keep in mind**
- It learned from one city and about one year of data
- We tested it with recorded temperatures; a real forecast adds some error
- It cannot guess surprises such as guests or a new appliance
""")


def main() -> None:
    st.set_page_config(page_title="Tomorrow's Electricity", page_icon=":material/lightbulb:", layout="centered")
    st.html(CSS)

    if not MODEL_FILE.exists():
        st.error("No trained model found. Run `python src/train.py` first.")
        st.stop()
    bundle = load_model()

    st.html(HERO)
    dataset, own, performance, about = st.tabs(
        [":material/location_city: Real homes", ":material/favorite: My home",
         ":material/monitoring: How good is it?", ":material/local_florist: About"])
    with dataset:
        dataset_tab(bundle)
    with own:
        own_home_tab(bundle)
    with performance:
        performance_tab(bundle)
    with about:
        about_tab(bundle)


if __name__ == "__main__":
    main()
