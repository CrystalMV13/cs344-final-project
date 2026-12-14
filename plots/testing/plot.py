import warnings
from pathlib import Path

import matplotlib.axes as mpl_axes
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score

warnings.filterwarnings("ignore")

out_dir = Path(__file__).parent

DATE = "2026-11-14"

RATING_CUTOFFS: list[int | float] = [5.3, 6.2, 7.1]  # 25th, 50th, and 75th percentiles
RATING_CATEGORIES = [
    f"{minimum}-{round(maximum - 0.1, 1)}"  # don't include minimum of next boundary in name
    for minimum, maximum in zip([0.0] + RATING_CUTOFFS, RATING_CUTOFFS + [10.1])
]

model_fp = Path("models/main/model.keras")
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


model = tf.keras.models.load_model(model_fp)

with (model_fp.parent / "features.txt").open() as file:
    features = [line.strip() for line in file]

y_val = categorize_ratings(val_df.loc[:, "averageRating"])
y_test = categorize_ratings(test_df.loc[:, "averageRating"])

features_to_drop = set(val_df.columns) - set(features)
y_val_pred = np.argmax(model.predict(val_df.drop(columns=list(features_to_drop))), axis=1)
y_test_pred = np.argmax(model.predict(test_df.drop(columns=list(features_to_drop))), axis=1)

fig, (val_confusion_ax, test_confusion_ax) = plt.subplots(
    1,
    2,
    figsize=(12, 6),
    constrained_layout=True,
)

ConfusionMatrixDisplay.from_predictions(
    y_val,
    y_val_pred,
    normalize="true",
    display_labels=RATING_CATEGORIES,
    ax=val_confusion_ax,
    colorbar=False,
)
ConfusionMatrixDisplay.from_predictions(
    y_test, y_test_pred, normalize="true", display_labels=RATING_CATEGORIES, ax=test_confusion_ax
)

val_confusion_ax.set_title("Validation data")
test_confusion_ax.set_title("Testing data")

fig.savefig(out_dir / "confusion_matrices.png", dpi=300)


with (out_dir / "val_classification_report.txt").open("w") as file:
    file.write(str(classification_report(y_val, y_val_pred, target_names=RATING_CATEGORIES)))

with (out_dir / "test_classification_report.txt").open("w") as file:
    file.write(str(classification_report(y_test, y_test_pred, target_names=RATING_CATEGORIES)))
