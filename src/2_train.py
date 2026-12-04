from pathlib import Path

import tensorflow as tf
import pandas as pd

import matplotlib.pyplot as plt

DATE = "2026-11-14"
DATA_DIR = Path("data")
MODELS_DIR = Path("models")

NUM_EPOCHS: int = 10
BATCH_SIZE: int = 64

# These are the rating cutoffs to use, as a list of numbers.
# For each consecutive ratings min, max in this list, one class is made for
# all ratings such that min <= rating < max. Anything below the first number
# and above the last number is also its own class.
# For example, if rating_cutoffs == [3, 7], then the following ranges will each
# be its own rating class: [0, 3), [3, 7), [7, 10], assuming the original ratings
# are all in the range 0-10, inclusive.
# Set to None to make the model treat this as a regression problem.
RATING_CUTOFFS: list[int | float] | None = [1, 2, 3, 4, 5, 6, 7, 8, 9]

# Architecture of the model. The appropriate output layer is automatically appended
# by make_model from the above-defined RATING_CUTOFFS, so
# DO NOT PUT OUTPUT LAYER HERE
ARCHITECTURE = [
    tf.keras.layers.Dense(
        128, activation="relu", kernel_regularizer="l1_l2", bias_regularizer="l1_l2"
    ),
    tf.keras.layers.Dropout(0.25),
    tf.keras.layers.Dense(
        64, activation="relu", kernel_regularizer="l1_l2", bias_regularizer="l1_l2"
    ),
    tf.keras.layers.Dropout(0.25),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.25),
    tf.keras.layers.Dense(16, activation="relu"),
]


def save_rating_categories(fp: Path) -> None:
    """
    Saves the rating categories as lines in a text file, which can be read as
    class names. Specifically, at each line, specifies the minimum and maximum
    of the rating category.

    Parameters
    ----------
    fp : Path
        Path to save the rating categories to. Will be overwritten.
    """
    if RATING_CUTOFFS is None:
        raise ValueError("save_rating_categories should be called only if RATING_CUTOFFS is None!")

    category_names = [
        f"{minimum}-{maximum}\n"
        for minimum, maximum in zip([0] + RATING_CUTOFFS, RATING_CUTOFFS + [10])
    ]

    with fp.open("w") as file:
        file.writelines(category_names)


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


def make_model() -> tf.keras.Model:
    """
    Makes a model standard to our configuration. Utility function to enable
    training many models in succession.

    Returns
    -------
    tf.keras.Model
        A standard model using the above-defined ARCHITECTURE.
    """
    treat_as_regression = RATING_CUTOFFS is None
    if treat_as_regression:
        architecture = ARCHITECTURE + [tf.keras.layers.Dense(1, activation="linear")]
        loss = tf.keras.losses.MeanSquaredError()
        metrics = []
    else:
        num_classes = len(RATING_CUTOFFS) + 1  # pyright: ignore[reportArgumentType]
        architecture = ARCHITECTURE + [tf.keras.layers.Dense(num_classes, activation="softmax")]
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
        model = make_model()
    if excluded_features is None:
        excluded_features = []

    excluded_features += ["tconst", "averageRating"]

    X_train = titles_train.drop(excluded_features, axis="columns").values
    X_val = titles_val.drop(excluded_features, axis="columns").values
    y_train = titles_train["averageRating"].values
    y_val = titles_val["averageRating"].values

    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val), epochs=NUM_EPOCHS, batch_size=BATCH_SIZE
    )

    model.save(model_dir / "model.keras")
    pd.DataFrame(history.history).to_csv(model_dir / "history.csv")

    fig, ax = plt.subplots(1, 1)
    ax.plot(history.history["loss"], label="Training loss")
    ax.plot(history.history["val_loss"], label="Validation loss")
    ax.set_ylabel("Loss")
    ax.set_xlabel("Epoch")
    ax.legend()
    fig.savefig(model_dir / "training.png")


def main() -> None:
    titles_train = pd.read_csv(DATA_DIR / "featurized" / DATE / "train.csv")
    titles_val = pd.read_csv(DATA_DIR / "featurized" / DATE / "val.csv")

    main_model_dir = MODELS_DIR / "main"
    main_model_dir.mkdir(parents=True, exist_ok=True)

    if RATING_CUTOFFS is not None:
        titles_train["averageRating"] = categorize_ratings(titles_train["averageRating"])
        titles_val["averageRating"] = categorize_ratings(titles_val["averageRating"])
        save_rating_categories(main_model_dir / "rating_categories.txt")

    train_and_save_model(
        main_model_dir,
        titles_train,
        titles_val,
    )


if __name__ == "__main__":
    main()
