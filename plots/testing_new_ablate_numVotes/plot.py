from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score

MODEL_DATE = "2026-11-14"
NEW_DATA = "2026-12-16"

data_dir = Path("data")
model_dir = Path("models/ablated_numVotes")
out_dir = Path(__file__).parent


RATING_CUTOFFS: list[int | float] | None = [5.3, 6.2, 7.1]  # 25th, 50th, and 75th percentiles
RATING_CATEGORIES = (
    None
    if RATING_CUTOFFS is None
    else [
        f"{minimum}-{round(maximum - 0.1, 1)}"  # don't include minimum of next boundary in name
        for minimum, maximum in zip([1.0] + RATING_CUTOFFS, RATING_CUTOFFS + [10.1])
    ]
)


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


featurized_dir = data_dir / "featurized" / MODEL_DATE
train_df = pd.read_csv(featurized_dir / "train.csv", index_col="tconst")
val_df = pd.read_csv(featurized_dir / "val.csv", index_col="tconst")
test_df = pd.read_csv(featurized_dir / "test.csv", index_col="tconst")
old_df = pd.read_csv(featurized_dir / "all.csv", index_col="tconst")
new_df = pd.read_csv(data_dir / "featurized" / NEW_DATA / "all.csv", index_col="tconst")


model = tf.keras.models.load_model(model_dir / "model.keras")

with (model_dir / "categories.txt").open() as file:
    category_labels = [line.strip() for line in file]

with (model_dir / "features.txt").open() as file:
    features = [line.strip() for line in file]

features_to_drop = list(set(train_df) - set(features))

old_missing_ratings = old_df["averageRating"].isna()
old_missing_tconsts = old_missing_ratings.loc[old_missing_ratings].index

has_new_ratings = ~new_df["averageRating"].isna()
has_new_tconsts = has_new_ratings.loc[has_new_ratings].index

tconsts_to_predict = list(set(old_missing_tconsts) & set(has_new_tconsts))

print(f"Predicting ratings for {len(tconsts_to_predict)} movies that now have ratings...")

X = old_df.drop(columns=features_to_drop).loc[tconsts_to_predict]
X_new = new_df.drop(columns=features_to_drop).loc[tconsts_to_predict]
y = categorize_ratings(new_df.loc[tconsts_to_predict, "averageRating"])
y_pred = pd.Series(np.argmax(model.predict(X), axis=1), index=X.index)
y_new_pred = pd.Series(np.argmax(model.predict(X_new), axis=1), index=X_new.index)

with (out_dir / "old_predicts_new_classification_report.txt").open("w") as file:
    file.write(str(classification_report(y, y_pred, target_names=RATING_CATEGORIES)))

with (out_dir / "new_predicts_new_classification_report.txt").open("w") as file:
    file.write(str(classification_report(y, y_new_pred, target_names=RATING_CATEGORIES)))

with (out_dir / "missing_features_old.txt").open("w") as file:
    file.write(str(X.isna().sum()))

with (out_dir / "missing_features_new.txt").open("w") as file:
    file.write(str(X_new.isna().sum()))


fig, (val_confusion_ax, test_confusion_ax) = plt.subplots(
    1,
    2,
    figsize=(12, 6),
    constrained_layout=True,
)

ConfusionMatrixDisplay.from_predictions(
    y,
    y_pred,
    normalize="true",
    display_labels=RATING_CATEGORIES,
    ax=val_confusion_ax,
    colorbar=False,
)
ConfusionMatrixDisplay.from_predictions(
    y, y_new_pred, normalize="true", display_labels=RATING_CATEGORIES, ax=test_confusion_ax
)

val_confusion_ax.set_title("Predictions from 11/14/2026 data")
test_confusion_ax.set_title("Predictions from 12/16/2026 data")

fig.savefig(out_dir / "confusion_matrices.png", dpi=300)
