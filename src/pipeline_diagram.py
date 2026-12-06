"""Draw the system pipeline diagram used in the report.

Output: report/figures/pipeline.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from features import ROOT

# Black and white: unfilled boxes with black borders, so the figure prints cleanly.
BLUE = GREEN = ORANGE = "white"
INK = "black"


def box(axes, x, y, text, colour):
    axes.add_patch(FancyBboxPatch((x - 1.45, y - 0.55), 2.9, 1.1, boxstyle="round,pad=0.05",
                                  facecolor=colour, edgecolor=INK, linewidth=1.2))
    axes.text(x, y, text, ha="center", va="center", fontsize=8.5, color=INK)


def arrow(axes, start, end):
    axes.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": INK})


def main() -> None:
    figure, axes = plt.subplots(figsize=(10, 6.2))
    axes.set_xlim(0, 14)
    axes.set_ylim(0, 8.6)
    axes.axis("off")

    axes.text(0.1, 8.35, "A. Training (done once)", fontsize=11, weight="bold")
    # Row 1: data preparation
    box(axes, 1.75, 7.3, "PRECON minute readings\n+ house metadata", BLUE)
    box(axes, 5.25, 7.3, "Cleaning\ndaily kWh, invalid days\n(prepare_data.py)", GREEN)
    box(axes, 8.75, 7.3, "Feature building\n20 inputs\n(features.py)", GREEN)
    box(axes, 12.25, 7.3, "Open-Meteo\nLahore temperature\n(get_weather.py)", BLUE)
    arrow(axes, (3.25, 7.3), (3.75, 7.3))
    arrow(axes, (6.75, 7.3), (7.25, 7.3))
    arrow(axes, (10.75, 7.3), (10.25, 7.3))

    # Row 2: modelling
    box(axes, 8.75, 5.3, "Split by date\ntrain / validation / test", GREEN)
    box(axes, 5.25, 5.3, "Train and compare\nbaseline, linear regression,\nrandom forest (train.py)", GREEN)
    box(axes, 1.75, 5.3, "Choose on validation,\nscore on test,\nsave model.joblib", ORANGE)
    arrow(axes, (8.75, 6.7), (8.75, 5.9))
    arrow(axes, (7.25, 5.3), (6.75, 5.3))
    arrow(axes, (3.75, 5.3), (3.25, 5.3))

    axes.text(0.1, 3.4, "B. Using the app (every prediction)", fontsize=11, weight="bold")
    box(axes, 1.75, 2.1, "User input\n7 days of units, date,\ntemperature, home", BLUE)
    box(axes, 5.25, 2.1, "Same feature functions\nas training", GREEN)
    box(axes, 8.75, 2.1, "Random forest\n(loaded from file)", ORANGE)
    box(axes, 12.25, 2.1, "Result\ntomorrow's kWh,\nadvice and chart", ORANGE)
    for x in (3.25, 6.75, 10.25):
        arrow(axes, (x, 2.1), (x + 0.5, 2.1))

    # The saved model feeds the app.
    axes.plot([1.75, 1.75], [4.7, 4.0], color=INK, linewidth=1, linestyle="--")
    axes.plot([1.75, 8.75], [4.0, 4.0], color=INK, linewidth=1, linestyle="--")
    arrow(axes, (8.75, 4.0), (8.75, 2.7))
    axes.text(5.25, 4.15, "saved model", ha="center", fontsize=8)

    output = ROOT / "report" / "figures" / "pipeline.png"
    figure.savefig(output, dpi=200, bbox_inches="tight")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
