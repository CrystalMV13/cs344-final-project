import warnings
from pathlib import Path

import matplotlib.axes as mpl_axes
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

MODELS_DIR = Path("models")

def bar_chart(
    heights: np.ndarray,
    series_labels: list[str],
    category_labels: list[str],
    errors: np.ndarray | None = None,
    padding: float = 0.0,
    ax: mpl_axes.Axes | None = None,
    **kwargs,
) -> mpl_axes.Axes:
    """
    Generate a bar chart based on an array of heights. Note kwargs will be passed
    to the plt.br call.

    Parameters
    ----------
    heights : np.ndarray
        A 2D array of heights with shape (num_series, num_categories). One bar
        for each series and for each category will be generated, with the indicated
        height. Widths are calculated automatically such that each bar has the
        same width. Categories are grouped together, with different series given
        different colors.
    series_labels : list[str]
        Strings to label each series. Must have the same length as heights.shape[0].
    category_labels : list[str]
        Strings to label each category. Must have the same length as heights.shape[1].
    errors : np.ndarray | None, optional
        An array with the same shape as heights, giving the length of the error bar
        at that bar, by default None
    padding : float, optional
        Padding to give between bars of different categories, as a proportion of
        the total bar width between all series in a category.
    ax : mpl_axes.Axes, optional
        matplotlib axes to use, if desired. If None, one is created.
    """
    if ax is None:
        _, ax = plt.subplots()

    num_series, num_categories = heights.shape

    # We need to give matplotlib x values numerically.
    x = np.linspace(0, num_categories, num_categories)
    bar_width = (1 - padding) / num_series

    for i, h in enumerate(heights):
        error = errors[i] if errors is not None else None
        ax.bar(
            (padding / 2) + x + i * bar_width,
            h,
            bar_width,
            label=series_labels[i],
            yerr=error,
            **kwargs,
        )

    ax.set_xticks(
        x - (bar_width / 2) + 1 / 2,
        [genre.split("Genre_")[1] for genre in genre_columns],
        rotation=90,
    )

    # Not sure if this is entirely correct, but it looks good enough on the graph
    ax.set_xlim(0 - bar_width - padding, num_categories + 1)

    return ax


model_dirs = [MODELS_DIR / "main"]
model_dirs += sorted(MODELS_DIR.glob("ablated_*"))

results = []

for model_dir in model_dirs:
    hist_file = model_dir / "history.csv"
    f1_file = model_dir / "f1_score.txt"

    if not hist_file.exists() or not f1_file.exists():
        print(f"Skipping {model_dir.name} because history or f1_score file does not exist")
        continue
    history = pd.read_csv(hist_file)

    model_name = (
        "Full Model"
        if model_dir.name == "main"
        else model_dir.name.replace("ablated_", "Without ").replace("_", " ")
    )

    accuracy = history["val_accuracy"].iloc[-1]
    f1 = float(f1_file.read_text().strip())

    results.append(
        {
            "Model": model_name,
            "Accuracy": accuracy,
            "F1": f1,
        }
    )


results_df = pd.DataFrame(results)
print("\n ABLATION RESULTS \n")
print(results_df.to_string(index=False))


fig, ax = plt.subplots(
    figsize=(max(12, len(results_df) * 0.6), 6),
    constrained_layout=True,
)

bar_chart(
    heights=np.array([
        results_df["Accuracy"].values,
        results_df["F1"].values,
    ]),
    series_labels=["Validation Accuracy", "Weighted F1 Score"],
    category_labels=results_df["Model"].tolist(),
    padding=0.1,
    ax=ax,
)

ax.set_ylabel("Score")
ax.set_xlabel("Model")
ax.set_title("Ablation Study: Model Performance")
ax.set_ylim(0, 1)
ax.grid(axis="y", linestyle="--")

ax.legend()

fig.savefig("ablation_accuracy.png", dpi=300)

plt.show()