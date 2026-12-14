import warnings
from pathlib import Path

import matplotlib.axes as mpl_axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")

out_dir = Path(__file__).parent

DATE = "2026-11-14"

RATING_CUTOFFS: list[int | float] = [5.3, 6.2, 7.1]  # 25th, 50th, and 75th percentiles
RATING_CATEGORIES = [
    f"{minimum}-{round(maximum - 0.1, 1)}"  # don't include minimum of next boundary in name
    for minimum, maximum in zip([0.0] + RATING_CUTOFFS, RATING_CUTOFFS + [10.1])
]

MODELS_DIR = Path("models")
data_dir = Path("data")

featurized_dir = data_dir / "featurized" / DATE
train_df = pd.read_csv(featurized_dir / "train.csv", index_col="tconst")
val_df = pd.read_csv(featurized_dir / "val.csv", index_col="tconst")
test_df = pd.read_csv(featurized_dir / "test.csv", index_col="tconst")


def categorize_ratings(ratings: pd.Series) -> pd.Series:
    """
    Turn continuous ratings (that is, floats) into categories, based on RATING_CUTOFFS.
    The lowest ratings have the category label 0, and the highest have label len(RATING_CUTOFFS).

    Parameters
    ----------
    ratings : pd.Series
        The ratings to categorize.

    Returns
    -------
    pd.Series
        The categorized ratings.
    """

    def categorize_one_rating(rating: float) -> int:
        class_index = 0
        for rating_cutoff in RATING_CUTOFFS:  # pyright: ignore[reportOptionalIterable]
            if rating < rating_cutoff:
                return class_index

            class_index += 1

        return class_index

    return ratings.map(categorize_one_rating)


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
        category_labels,
        rotation=90,
    )

    # Not sure if this is entirely correct, but it looks good enough on the graph
    ax.set_xlim(0 - bar_width - padding, num_categories + 1)

    return ax


model_dirs = [MODELS_DIR / "main"]
model_dirs += sorted(MODELS_DIR.glob("ablated_*"))

train_f1s = []
val_f1s = []
test_f1s = []
model_names = []

for model_dir in model_dirs:
    model_fp = model_dir / "model.keras"
    model = tf.keras.models.load_model(model_fp)

    with (model_dir / "features.txt").open() as file:
        features = [line.strip() for line in file]

    # Drop unneeded features, leaving only those each model expects, in the order it expects
    features_to_drop = list(set(train_df.columns) - set(features))

    y_train = categorize_ratings(train_df.loc[:, "averageRating"])
    y_val = categorize_ratings(val_df.loc[:, "averageRating"])
    y_test = categorize_ratings(test_df.loc[:, "averageRating"])

    y_train_pred = np.argmax(model.predict(train_df.drop(columns=features_to_drop)), axis=1)
    y_val_pred = np.argmax(model.predict(val_df.drop(columns=features_to_drop)), axis=1)
    y_test_pred = np.argmax(model.predict(test_df.drop(columns=features_to_drop)), axis=1)

    model_name = "None" if model_dir.name == "main" else model_dir.name.replace("ablated_", "")

    model_names.append(model_name)
    train_f1s.append(f1_score(y_train, y_train_pred, average="weighted"))
    val_f1s.append(f1_score(y_val, y_val_pred, average="weighted"))
    test_f1s.append(f1_score(y_test, y_test_pred, average="weighted"))


fig, ax = plt.subplots(
    figsize=(8, 6),
    constrained_layout=True,
)

bar_chart(
    heights=np.stack([train_f1s, val_f1s, test_f1s], axis=0),
    series_labels=["Training data", "Validation data", "Testing data"],
    category_labels=model_names,
    padding=0.1,
    ax=ax,
)

ax.set_ylabel("Weighted F1 Score")
ax.set_xlabel("Ablated Features")
ax.set_title("Ablation Study: Model Performance")
ax.set_ylim(0.41, 0.46)
ax.grid(axis="y", linestyle="--")

ax.legend()

fig.savefig(out_dir / "ablation_accuracy.png", dpi=300)

plt.show()


print(min(train_f1s))
print(min(val_f1s))
print(min(test_f1s))

print(max(train_f1s))
print(max(val_f1s))
print(max(test_f1s))
