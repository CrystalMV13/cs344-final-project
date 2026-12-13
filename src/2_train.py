import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import tensorflow as tf
from joblib import Parallel, delayed
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    f1_score,
)

DATE = "2026-11-14"
DATA_DIR = Path("data")
MODELS_DIR = Path("models")

NUM_EPOCHS: int = 50
BATCH_SIZE: int = 512
RUN_ABLATION = True  # whether to train  model for each ablated feature
N_JOBS = 8  # number of ablated feature trinings to run in parallel

# These are the rating cutoffs to use, as a list of numbers.
# For each consecutive ratings min, max in this list, one class is made for
# all ratings such that min <= rating < max. Anything below the first number
# and above the last number is also its own class.
# For example, if rating_cutoffs == [3, 7], then the following ranges will each
# be its own rating class: [0, 3), [3, 7), [7, 10], assuming the original ratings
# are all in the range 0-10, inclusive.
# Set to None to make the model treat this as a regression problem.
# RATING_CUTOFFS: list[int | float] | None = [5.5, 8]
# RATING_CUTOFFS: list[int | float] | None = [5.7, 6.8]  # 33.33 and 66.67 percentiles
RATING_CUTOFFS: list[int | float] | None = [5.3, 6.2, 7.1]  # 25th, 50th, and 75th percentiles
RATING_CATEGORIES = (
    None
    if RATING_CUTOFFS is None
    else [
        f"{minimum}-{round(maximum - 0.1, 1)}"  # don't include minimum of next boundary in name
        for minimum, maximum in zip([0.0] + RATING_CUTOFFS, RATING_CUTOFFS + [10.1])
    ]
)

# Architecture of the model. The appropriate output layer is automatically appended
# by make_model from the above-defined RATING_CUTOFFS, so
# DO NOT PUT OUTPUT LAYER HERE
# MAKE_ARCHITECTURE = lambda: [
#     tf.keras.layers.Dense(
#         128, activation="relu", kernel_regularizer="l1_l2", bias_regularizer="l1_l2"
#     ),
#     tf.keras.layers.Dropout(0.25),
#     tf.keras.layers.Dense(
#         64, activation="relu", kernel_regularizer="l1_l2", bias_regularizer="l1_l2"
#     ),
#     tf.keras.layers.Dropout(0.25),
#     tf.keras.layers.Dense(32, activation="relu"),
#     tf.keras.layers.Dropout(0.25),
#     tf.keras.layers.Dense(16, activation="relu"),
# ]

MAKE_ARCHITECTURE = lambda: [
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
]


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


def make_model(suffix: str) -> tf.keras.Model:
    """
    Makes a model standard to our configuration. Utility function to enable
    training many models in succession.

    Parameters
    ----------
    suffix : str
        Suffix to add to layer names. Mainly to avoid naming conflicts with joblib
        parallel training.

    Returns
    -------
    tf.keras.Model
        A standard model using the above-defined ARCHITECTURE.
    """
    treat_as_regression = RATING_CUTOFFS is None
    architecture = MAKE_ARCHITECTURE()
    if treat_as_regression:
        architecture += [tf.keras.layers.Dense(1, activation="linear")]
        loss = tf.keras.losses.MeanSquaredError()
        metrics = []
    else:
        num_classes = len(RATING_CUTOFFS) + 1  # pyright: ignore[reportArgumentType]
        architecture += [tf.keras.layers.Dense(num_classes, activation="softmax")]
        loss = tf.keras.losses.SparseCategoricalCrossentropy()
        metrics = ["accuracy"]

    model = tf.keras.Sequential(architecture)
    model.compile(
        optimizer="adam",
        loss=loss,
        metrics=metrics,
    )

    return model


def train_and_save_model(
    model_dir: Path,
    titles_train: pd.DataFrame,
    titles_val: pd.DataFrame,
    model: tf.keras.Model | None = None,
    excluded_features: list[str] | None = None,
) -> None:
    """
    Trains a model on the given training data, which it prepares by calling the
    column "averageRating" the label column and removes the "tconst" column
    from training. Additionally removes any specified columns from training.
    This model is saved to a file for later analysis, along with graphs and
    data on the training.

    Saves in particular 3 files:
    - `model.keras`: the file with the model.
    - `history.csv`: the history attribute of the returned object from `model.fit`.
    - `training.png`: a figure showing the loss through training.

    Parameters
    ----------
    model_dir : Path
        The directory into which to save the model and associated files.
    titles_train : pd.DataFrame
        A DataFrame with the training dataset.
    titles_val : pd.DataFrame
        A DataFrame with the validation dataset.
    model : tf.keras.Model | None, optional
        A model to train and save, or None, in which case a model is created
        automatically, by default None
    excluded_features : list[str] | None, optional
        A list of features to exclude from training. By default None.
    """
    if model is None:
        model = make_model(model_dir.name)
    if excluded_features is None:
        excluded_features = []

    model_dir.mkdir(parents=True, exist_ok=True)

    excluded_features += ["tconst", "averageRating"]
    included_features = sorted(set(titles_train.columns) - set(excluded_features))
    with (model_dir / "features.txt").open("w") as file:
        file.write("\n".join(included_features))

    X_train = titles_train.drop(excluded_features, axis="columns").values
    X_val = titles_val.drop(excluded_features, axis="columns").values
    y_train = titles_train.loc[:, "averageRating"].values
    y_val = titles_val.loc[:, "averageRating"].values

    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val), epochs=NUM_EPOCHS, batch_size=BATCH_SIZE
    )

    model.save(model_dir / "model.keras")
    pd.DataFrame(history.history).to_csv(model_dir / "history.csv")

    # dot from graphviz must be in $PATH for this to work
    if shutil.which("dot") is not None:
        tf.keras.utils.plot_model(
            model,
            to_file=model_dir / "model.LR.png",
            dpi=300,
            rankdir="LR",
            show_shapes=True,
            show_layer_activations=True,
        )

        tf.keras.utils.plot_model(
            model,
            to_file=model_dir / "model.TB.png",
            dpi=300,
            rankdir="TB",
            show_shapes=True,
            show_layer_activations=True,
        )

    # Loss plot

    treat_as_regression = RATING_CUTOFFS is None
    if treat_as_regression:
        fig, ax = plt.subplots(1, 1, constrained_layout=True, figsize=(6, 5))
        ax.plot(history.history["loss"], label="Training loss")
        ax.plot(history.history["val_loss"], label="Validation loss")
        ax.set_ylabel("Loss")
        ax.set_xlabel("Epoch")
        ax.legend()
        fig.savefig(model_dir / "training.png")
        return  # nothing else to do

    # Rest is for multiclass
    with (model_dir / "categories.txt").open("w") as file:
        # the types should be fine, we call this only if RATING_CATEGORIS is not None.
        file.write("\n".join(RATING_CATEGORIES))  # pyright: ignore[reportArgumentType, reportCallIssue]

    # Loss/Accuracy plot
    fig, (loss_ax, accuracy_ax) = plt.subplots(
        1, 2, constrained_layout=True, figsize=(12, 5), sharex=True
    )
    loss_ax.plot(history.history["loss"], label="Training loss")
    loss_ax.plot(history.history["val_loss"], label="Validation loss")
    loss_ax.set_ylabel("Loss")
    loss_ax.set_xlabel("Epoch")
    loss_ax.legend()
    accuracy_ax.plot(history.history["accuracy"], label="Training accuracy")
    accuracy_ax.plot(history.history["val_accuracy"], label="Validation accuracy")
    accuracy_ax.set_ylabel("Accuracy")
    accuracy_ax.set_xlabel("Epoch")
    accuracy_ax.legend()
    accuracy_ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    fig.savefig(model_dir / "training.png")

    y_pred = np.argmax(model.predict(X_val), axis=1)

    with (model_dir / "classification_report.txt").open("w") as file:
        file.write(str(classification_report(y_val, y_pred, target_names=RATING_CATEGORIES)))

    with (model_dir / "f1_score.txt").open("w") as file:
        file.write(str(f1_score(y_val, y_pred, average="weighted")))

    for normalize in ("all", "true", "pred"):
        confusion_fig, confusion_ax = plt.subplots(constrained_layout=True, figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_val,
            y_pred,
            display_labels=RATING_CATEGORIES,
            ax=confusion_ax,
            normalize=normalize,
        )
        confusion_fig.savefig(model_dir / f"confusion_matrix_normalized_{normalize}.png", dpi=300)


def main() -> None:
    titles_train = pd.read_csv(DATA_DIR / "featurized" / DATE / "train.csv", index_col="tconst")
    titles_val = pd.read_csv(DATA_DIR / "featurized" / DATE / "val.csv", index_col="tconst")

    main_model_dir = MODELS_DIR / "main"

    if RATING_CUTOFFS is not None:
        titles_train["averageRating"] = categorize_ratings(pd.Series(titles_train["averageRating"]))
        titles_val["averageRating"] = categorize_ratings(pd.Series(titles_val["averageRating"]))

    averageRatingFeatures = [
        "actorAverageRating",
        "directorAverageRating",
        "producerAverageRating",
        "writerAverageRating",
    ]

    main_model_job = delayed(train_and_save_model)(
        main_model_dir,
        titles_train,
        titles_val,
        excluded_features=averageRatingFeatures,
    )

    if not RUN_ABLATION:
        Parallel(n_jobs=1)([main_model_job])
        return

    features_to_ablate = set(titles_train.columns)
    features_to_ablate -= set(averageRatingFeatures)

    feature_ablated_jobs = [
        delayed(train_and_save_model)(
            MODELS_DIR / f"ablated_{ablated_feature}",
            titles_train,
            titles_val,
            excluded_features=averageRatingFeatures + [ablated_feature],
        )
        for ablated_feature in features_to_ablate
    ]

    Parallel(n_jobs=N_JOBS, prefer="processes")([main_model_job] + feature_ablated_jobs)


if __name__ == "__main__":
    main()
