from pathlib import Path

import matplotlib.colors as mpl_colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import umap

DATE = "2026-11-14"
SEED = 0  # for reproducibility

RATING_CUTOFFS: list[int | float] = [5.3, 6.2, 7.1]  # 25th, 50th, and 75th percentiles
RATING_CATEGORIES = [
    f"{minimum}-{round(maximum - 0.1, 1)}"  # don't include minimum of next boundary in name
    for minimum, maximum in zip([0.0] + RATING_CUTOFFS, RATING_CUTOFFS + [10.1])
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


model_fp = Path("models/main/model.keras")
model_features_fp = model_fp.parent / "features.txt"
data_dir = Path("data")
out_dir = Path(__file__).parent
featurized_dir = data_dir / "featurized" / DATE
train_df = pd.read_csv(featurized_dir / "train.csv", index_col="tconst")
val_df = pd.read_csv(featurized_dir / "val.csv", index_col="tconst")
test_df = pd.read_csv(featurized_dir / "test.csv", index_col="tconst")

model = tf.keras.models.load_model(model_fp)
with model_features_fp.open() as file:
    features = [line.strip() for line in file]

features_to_drop = list(set(train_df.columns) - set(features))

reducer = umap.UMAP(random_state=SEED)
reducer.fit(train_df.drop(columns="averageRating"))

# Keep engineered features for UMAP, as they do result in better clustering,
train_reduced = np.array(reducer.transform(train_df.drop(columns="averageRating")))
val_reduced = np.array(reducer.transform(val_df.drop(columns="averageRating")))
test_reduced = np.array(reducer.transform(test_df.drop(columns="averageRating")))

train_pred = np.argmax(model.predict(train_df.drop(columns=features_to_drop)), axis=1)
val_pred = np.argmax(model.predict(val_df.drop(columns=features_to_drop)), axis=1)
test_pred = np.argmax(model.predict(test_df.drop(columns=features_to_drop)), axis=1)

train_ratings = categorize_ratings(pd.Series(train_df["averageRating"]))
val_ratings = categorize_ratings(pd.Series(val_df["averageRating"]))
test_ratings = categorize_ratings(pd.Series(test_df["averageRating"]))


actual_rating_fig, actual_rating_axes = plt.subplots(
    1, 3, figsize=(10, 4), constrained_layout=True, sharex=True, sharey=True
)
pred_rating_fig, pred_rating_axes = plt.subplots(
    1, 3, figsize=(10, 4), constrained_layout=True, sharex=True, sharey=True
)
both_rating_fig, both_rating_axes = plt.subplots(
    2, 3, figsize=(10, 7), constrained_layout=True, sharex=True, sharey=True
)

ratings_cmap = plt.get_cmap("Set2")

for i, (ratings, df, umap_points) in enumerate(
    zip(
        [train_ratings, val_ratings, test_ratings],
        [train_df, val_df, test_df],
        [train_reduced, val_reduced, test_reduced],
    )
):
    for rating_index, rating_category in enumerate(RATING_CATEGORIES):
        color = mpl_colors.rgb2hex(ratings_cmap(rating_index))
        mask = ratings == rating_index

        actual_rating_axes[i].scatter(
            umap_points[mask, 0],
            umap_points[mask, 1],
            c=color,
            s=1,
            edgecolor="none",
            alpha=0.1,
            label=rating_category,
        )

        both_rating_axes[0, i].scatter(
            umap_points[mask, 0],
            umap_points[mask, 1],
            c=color,
            s=1,
            edgecolor="none",
            alpha=0.1,
            label=rating_category,
        )

for i, (pred, umap_points) in enumerate(
    zip([train_pred, val_pred, test_pred], [train_reduced, val_reduced, test_reduced])
):
    for rating_index, rating_category in enumerate(RATING_CATEGORIES):
        color = mpl_colors.rgb2hex(ratings_cmap(rating_index))
        mask = pred == rating_index

        pred_rating_axes[i].scatter(
            umap_points[mask, 0],
            umap_points[mask, 1],
            c=color,
            s=1,
            edgecolor="none",
            alpha=0.1,
            label=rating_category,
        )

        both_rating_axes[1, i].scatter(
            umap_points[mask, 0],
            umap_points[mask, 1],
            c=color,
            s=1,
            edgecolor="none",
            alpha=0.1,
            label=rating_category,
        )

for ax in [actual_rating_axes[0], pred_rating_axes[0], both_rating_axes[0, 0]]:
    ax.set_title("Training data")
for ax in [actual_rating_axes[1], pred_rating_axes[1], both_rating_axes[0, 1]]:
    ax.set_title("Validation data")
for ax in [actual_rating_axes[2], pred_rating_axes[2], both_rating_axes[0, 2]]:
    ax.set_title("Testing data")

for ax in list(actual_rating_axes) + list(pred_rating_axes) + list(both_rating_axes[1, :]):
    ax.set_xlabel("UMAP Component 1")
for ax in [actual_rating_axes[0], pred_rating_axes[0]]:
    ax.set_ylabel("UMAP Component 2")

both_rating_axes[0, 0].set_ylabel("averageRating\nUMAP Component 2")
both_rating_axes[1, 0].set_ylabel("Predicted averageRating\nUMAP Component 2")

# Assume same legend and handles for each figure's axes
actual_rating_leg = actual_rating_fig.legend(
    *actual_rating_axes.flat[-1].get_legend_handles_labels(),
    markerscale=10,
    loc="outside upper center",
    ncol=len(RATING_CATEGORIES),
)
pred_rating_leg = pred_rating_fig.legend(
    *pred_rating_axes.flat[-1].get_legend_handles_labels(),
    markerscale=10,
    loc="outside upper center",
    ncol=len(RATING_CATEGORIES),
)
both_rating_leg = both_rating_fig.legend(
    *both_rating_axes.flat[-1].get_legend_handles_labels(),
    markerscale=10,
    loc="outside upper center",
    ncol=len(RATING_CATEGORIES),
)

for leg in [actual_rating_leg, pred_rating_leg, both_rating_leg]:
    # set legend markers to full opacity, thanks to: https://stackoverflow.com/a/42403471
    for lh in leg.legend_handles:
        if lh is not None:
            lh.set_alpha(1)

actual_rating_fig.savefig(out_dir / "actual_rating.png", dpi=300)
pred_rating_fig.savefig(out_dir / "predicted_rating.png", dpi=300)
both_rating_fig.savefig(out_dir / "ratings.png", dpi=300)


#
# GENRES FIG
#

# Need larger cmap for genres. Not colorblind-friendly, but good enough for this project.
larger_cmap = []
for cmap_name in ("Set1", "Set3", "tab10_r"):
    cmap = plt.get_cmap(cmap_name)
    for i in range(cmap.N):
        larger_cmap.append(mpl_colors.rgb2hex(cmap(i)))

genre_columns = [column for column in train_df.columns if column.startswith("Genre_")]
# genre_colors = plt.get_cmap("hsv")(np.linspace(0, 1, len(genre_columns)))
genre_colors = larger_cmap

fig, axes = plt.subplots(1, 3, figsize=(10, 5), constrained_layout=True, sharex=True, sharey=True)
for ax, df, umap_points in zip(
    axes,
    [train_df, val_df, test_df],
    [train_reduced, val_reduced, test_reduced],
):
    for column, color in zip(genre_columns, genre_colors):
        genre_mask = df[column].astype(bool)
        ax.scatter(
            umap_points[genre_mask, 0],
            umap_points[genre_mask, 1],
            label=column.split("Genre_")[1],
            c=mpl_colors.rgb2hex(color),
            s=1,
            edgecolor="none",
            alpha=0.1,
        )
for ax in axes:
    ax.set_xlabel("UMAP Component 1")
axes[0].set_ylabel("UMAP Component 2")
leg = fig.legend(
    *axes.flat[-1].get_legend_handles_labels(), markerscale=10, loc="outside upper center", ncol=7
)

# set legend markers to full opacity, thanks to: https://stackoverflow.com/a/42403471
for lh in leg.legend_handles:
    if lh is not None:
        lh.set_alpha(1)

fig.savefig(out_dir / "genres.png", dpi=300)

#
# OTHER FEATURES FIGD
#
other_features = [
    "isAdult",
    "startYear",
    "runtimeMinutes",
    "numVotes",
    "actorAverageRating",
    "writerAverageRating",
    "producerAverageRating",
    "directorAverageRating",
    "actorPageRank",
    "averageRating",
]
for feature in other_features:
    fig, axes = plt.subplots(
        1, 3, figsize=(10, 3), constrained_layout=True, sharex=True, sharey=True
    )

    vmins = [np.percentile(df[feature], 1) for df in [train_df, val_df, test_df]]
    vmaxs = [np.percentile(df[feature], 99) for df in [train_df, val_df, test_df]]

    scatters = [
        ax.scatter(
            umap_points[:, 0],
            umap_points[:, 1],
            c=df[feature],
            edgecolor="none",
            s=1,
            vmin=vmin,
            vmax=vmax,
        )
        for ax, vmin, vmax, df, umap_points in zip(
            axes,
            vmins,
            vmaxs,
            [train_df, val_df, test_df],
            [train_reduced, val_reduced, test_reduced],
        )
    ]

    fig.colorbar(scatters[-1], ax=axes.ravel().tolist(), label=feature)

    for ax in axes:
        ax.set_xlabel("UMAP Component 1")
    axes[0].set_ylabel("UMAP Component 2")

    for scatter in scatters:
        scatter.set_alpha(0.1)

    fig.savefig(out_dir / f"{feature}.png", dpi=300)
