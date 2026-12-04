"""Look beyond the average error: where does the model do well and badly?

Uses the saved model on the April-May 2019 test days.
Output: printed tables and report/error_by_usage.csv

Run from the project folder, after training:  python src/analyse_results.py
"""
import joblib
import pandas as pd

from features import FEATURES_FILE, ROOT

TEST_START = "2019-04-01"


def main() -> None:
    bundle = joblib.load(ROOT / "models" / "model.joblib")
    table = pd.read_csv(FEATURES_FILE, parse_dates=["date"])
    test = table[table["date"] >= TEST_START].copy()
    test["predicted"] = bundle["model"].predict(test[bundle["features"]])
    test["error"] = (test["predicted"] - test["kwh"]).abs()
    test["baseline_error"] = (test["lag1"] - test["kwh"]).abs()

    print(f"Test rows: {len(test)}")
    print(f"Median absolute error: {test['error'].median():.2f} kWh")
    print(f"Within 2 kWh: {(test['error'] <= 2).mean():.1%}")
    print(f"Within 20% of actual: model {(test['error'] <= 0.2 * test['kwh']).mean():.1%}, "
          f"baseline {(test['baseline_error'] <= 0.2 * test['kwh']).mean():.1%}")

    # Split the test days into three equal-sized groups by how much was really used.
    test["usage_group"] = pd.qcut(test["kwh"], 3, labels=["low", "medium", "high"])
    by_usage = test.groupby("usage_group", observed=True)[["kwh", "error", "baseline_error"]].mean()
    by_usage.to_csv(ROOT / "report" / "error_by_usage.csv", float_format="%.2f")
    print("\nAverage by usage group:\n" + by_usage.round(2).to_string())

    columns = ["house", "date", "lag1", "kwh", "predicted", "error"]
    typical = test.iloc[(test["error"] - test["error"].median()).abs().argsort()[:2]]
    for title, rows in [
        ("Typical cases", typical),
        ("Worst cases", test.nlargest(3, "error")),
        ("Where the model helped most", test.loc[(test["baseline_error"] - test["error"]).nlargest(3).index]),
    ]:
        print(f"\n{title}:\n" + rows[columns].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
