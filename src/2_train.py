from pathlib import Path

import tensorflow as tf
import pandas as pd

import matplotlib.pyplot as plt

DATE = "2026-11-14"
DATA_DIR = Path("data")
MODELS_DIR = Path("models")

NUM_EPOCHS = 10
BATCH_SIZE = 64

ARCHITECTURE = [
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="linear"),
]


def make_model() -> tf.keras.Model:
    """
    Makes a model standard to our configuration. Utility function to enable
    training many models in succession.

    Returns
    -------
    tf.keras.Model
        A standard model using the above-defined ARCHITECTURE.
    """
    model = tf.keras.Sequential(ARCHITECTURE)
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.MeanSquaredError(),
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
    ax.set_ylabel("Mean squared error")
    ax.set_xlabel("Epoch")
    ax.legend()
    fig.savefig(model_dir / "training.png")


def main() -> None:
    titles_train = pd.read_csv(DATA_DIR / "featurized" / DATE / "train.csv")
    titles_val = pd.read_csv(DATA_DIR / "featurized" / DATE / "val.csv")

    main_model_dir = MODELS_DIR / "main"
    main_model_dir.mkdir(parents=True, exist_ok=True)

    train_and_save_model(
        main_model_dir,
        titles_train,
        titles_val,
    )


if __name__ == "__main__":
    main()
