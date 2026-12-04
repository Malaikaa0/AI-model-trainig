"""Train the models, choose one, score it on unseen months and save it.

The split is by date, so a model is always scored on days later than the ones it learned from:
    train      : before 1 February 2019
    validation : February and March 2019  (used to choose settings and the model)
    test       : April and May 2019       (used only for the final score)

Each model is tried with and without temperature inputs. Temperature was added
after a first test run without it, so the test score is not a completely fresh one.

Run from the project folder:  python src/train.py
"""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from features import BASE_FEATURES, FEATURES, FEATURES_FILE, ROOT, TARGET

MODEL_FILE = ROOT / "models" / "model.joblib"
RESULTS_FILE = ROOT / "report" / "results.csv"
FIGURES_DIR = ROOT / "report" / "figures"

VALIDATION_START = "2019-02-01"
TEST_START = "2019-04-01"
SEED = 42  # same random numbers every run, so results can be reproduced
INPUT_SETS = {"without temperature": BASE_FEATURES, "with temperature": FEATURES}
BLEND = "Average of yesterday and 7-day mean"  # a second, stronger baseline
BASELINES = ["Same as yesterday", BLEND]


def new_forest(min_samples_leaf: int) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=200, min_samples_leaf=min_samples_leaf, max_features=0.5,
        random_state=SEED, n_jobs=-1,
    )


def score(actual: pd.Series, predicted) -> dict:
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "R2": r2_score(actual, predicted),
    }


def fit_and_predict(model, features: list, learn: pd.DataFrame, evaluate: pd.DataFrame):
    model.fit(learn[features], learn[TARGET])
    return model.predict(evaluate[features])


def main() -> None:
    table = pd.read_csv(FEATURES_FILE, parse_dates=["date"])
    train = table[table["date"] < VALIDATION_START]
    validation = table[(table["date"] >= VALIDATION_START) & (table["date"] < TEST_START)]
    test = table[table["date"] >= TEST_START]
    print(f"Rows  train: {len(train)}  validation: {len(validation)}  test: {len(test)}")

    # 1. For each input set, choose the forest's leaf size on the validation months.
    candidates = {}
    for inputs, features in INPUT_SETS.items():
        leaf_errors = {
            leaf: mean_absolute_error(
                validation[TARGET], fit_and_predict(new_forest(leaf), features, train, validation))
            for leaf in (1, 5, 20, 50)
        }
        best_leaf = min(leaf_errors, key=leaf_errors.get)
        print(f"Forest {inputs}: validation MAE by leaf size",
              {k: round(v, 3) for k, v in leaf_errors.items()})
        candidates[("Linear regression", inputs)] = LinearRegression()
        candidates[("Random forest", inputs)] = new_forest(best_leaf)

    # 2. Compare every method on validation, then on test.
    #    For the test score the models also learn from the validation months.
    rows = []
    for split, learn, evaluate in [
        ("validation", train, validation),
        ("test", pd.concat([train, validation]), test),
    ]:
        # Baselines need no learning.
        rows.append({"split": split, "model": "Same as yesterday", "inputs": "yesterday only",
                     **score(evaluate[TARGET], evaluate["lag1"])})
        rows.append({"split": split, "model": BLEND, "inputs": "yesterday and 7-day mean",
                     **score(evaluate[TARGET], (evaluate["lag1"] + evaluate["mean7"]) / 2)})
        for (name, inputs), model in candidates.items():
            predicted = fit_and_predict(model, INPUT_SETS[inputs], learn, evaluate)
            rows.append({"split": split, "model": name, "inputs": inputs,
                         **score(evaluate[TARGET], predicted)})

    results = pd.DataFrame(rows)
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_FILE, index=False, float_format="%.3f")
    print(results.round(3).to_string(index=False))

    # 3. Pick the model and inputs with the lowest validation error. Test scores play no part.
    ml_validation = results[(results["split"] == "validation") & (~results["model"].isin(BASELINES))]
    best = ml_validation.loc[ml_validation["MAE"].idxmin()]
    best_name, best_inputs = best["model"], best["inputs"]
    best_features = INPUT_SETS[best_inputs]
    best_model = candidates[(best_name, best_inputs)]  # already fitted on train + validation
    predicted = best_model.predict(test[best_features])
    test_mae = mean_absolute_error(test[TARGET], predicted)
    print(f"\nChosen: {best_name} {best_inputs}  (test MAE {test_mae:.3f} kWh)")
    for month, rows_in_month in test.assign(predicted=predicted).groupby(test["date"].dt.month_name()):
        error = rows_in_month["predicted"] - rows_in_month[TARGET]
        print(f"  {month}: MAE {error.abs().mean():.3f}  average over/under {error.mean():+.3f}")

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "name": best_name, "features": best_features, "test_mae": test_mae},
                MODEL_FILE, compress=3)

    # 4. Charts: predicted against actual, and which inputs matter most.
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 5))
    plt.scatter(test[TARGET], predicted, s=6, alpha=0.4)
    top = max(test[TARGET].max(), predicted.max())
    plt.plot([0, top], [0, top], color="black", linewidth=1)
    plt.xlabel("Actual daily use (kWh)")
    plt.ylabel("Predicted (kWh)")
    plt.title(f"{best_name}: April-May 2019")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "5_predicted_vs_actual.png", dpi=150)
    plt.close()

    # Permutation importance: how much the error grows when one input is shuffled.
    importance = permutation_importance(
        best_model, test[best_features], test[TARGET],
        scoring="neg_mean_absolute_error", n_repeats=5, random_state=SEED,
    )
    ranked = pd.Series(importance.importances_mean, index=best_features).sort_values()
    ranked.rename_axis("input").rename("error_increase").sort_values(ascending=False).to_csv(
        RESULTS_FILE.with_name("importance.csv"), float_format="%.4f")
    plt.figure(figsize=(7, 5))
    plt.barh(ranked.index, ranked.values)
    plt.xlabel("Increase in error (kWh) when the input is shuffled")
    plt.title("Which inputs the model relies on")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "6_importance.png", dpi=150)
    plt.close()
    print("\nTop inputs:\n" + ranked.tail(6)[::-1].round(3).to_string())
    print(f"\nModel file: {MODEL_FILE.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
