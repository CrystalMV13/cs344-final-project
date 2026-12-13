import warnings
from pathlib import Path

import matplotlib.axes as mpl_axes
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATE = "2026-11-14"

data_dir = Path("data")
featurized_dir = data_dir / "featurized" / DATE

out_dir = Path(__file__).parent

train_df = pd.read_csv(featurized_dir / "train.csv", index_col="tconst")
val_df = pd.read_csv(featurized_dir / "val.csv", index_col="tconst")
test_df = pd.read_csv(featurized_dir / "test.csv", index_col="tconst")

genre_columns = sorted([colname for colname in train_df.columns if colname.startswith("Genre")])

genres_train = train_df[genre_columns]
genres_val = val_df[genre_columns]
genres_test = test_df[genre_columns]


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


fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.5, 4), constrained_layout=True)

proportion_ax, ratings_ax = axes
series_labels = ["Training data", "Validation data", "Testing data"]

bar_chart(
    np.stack(
        [
            genres_train.sum() / len(genres_train),
            genres_val.sum() / len(genres_val),
            genres_test.sum() / len(genres_test),
        ]
    ),
    series_labels,
    [genre.split("Genre_")[1] for genre in genre_columns],
    padding=0.1,
    ax=proportion_ax,
)
proportion_ax.set_ylabel("Proportion")
proportion_ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
proportion_ax.set_yticks([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4], minor=True)
proportion_ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
proportion_ax.grid(visible=True, which="both", linestyle="--", axis="y")

bar_chart(
    np.stack(
        [
            [
                train_df.loc[train_df[genre_column].astype(bool), "averageRating"].mean()
                for genre_column in genre_columns
            ],
            [
                val_df.loc[val_df[genre_column].astype(bool), "averageRating"].mean()
                for genre_column in genre_columns
            ],
            [
                test_df.loc[test_df[genre_column].astype(bool), "averageRating"].mean()
                for genre_column in genre_columns
            ],
        ]
    ),
    series_labels,
    [genre.split("Genre_")[1] for genre in genre_columns],
    padding=0.1,
    ax=ratings_ax,
    errors=np.stack(
        [
            [
                train_df.loc[train_df[genre_column].astype(bool), "averageRating"].std()
                for genre_column in genre_columns
            ],
            [
                val_df.loc[val_df[genre_column].astype(bool), "averageRating"].std()
                for genre_column in genre_columns
            ],
            [
                test_df.loc[test_df[genre_column].astype(bool), "averageRating"].std()
                for genre_column in genre_columns
            ],
        ]
    ),
)
ratings_ax.set_ylabel("Mean rating per genre")
ratings_ax.set_xlabel("Genre")
ratings_ax.set_ylim(0, 10)
ratings_ax.set_yticks(np.linspace(0, 10, 21), minor=True)
ratings_ax.grid(visible=True, which="major", linestyle="--", axis="y")

fig.legend(series_labels)
fig.align_labels()

fig.savefig(out_dir / "genres.png", dpi=300)
