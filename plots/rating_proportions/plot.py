import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

caption = """
Histogram of the proportion of each rating present in each of the training, validation, and testing sets. Note that ratings are given in increments of 0.1, so each bin contains only one possible rating.
"""

DATE = "2026-11-14"

data_dir = Path("data")
featurized_dir = data_dir / "featurized" / DATE

out_dir = Path(__file__).parent

train_df = pd.read_csv(featurized_dir / "train.csv", index_col="tconst")
val_df = pd.read_csv(featurized_dir / "val.csv", index_col="tconst")
test_df = pd.read_csv(featurized_dir / "test.csv", index_col="tconst")

genre_columns = [colname for colname in train_df.columns if colname.startswith("Genre")]

genres_train = train_df[genre_columns]
genres_val = val_df[genre_columns]
genres_test = test_df[genre_columns]


fig, ax = plt.subplots(1, 1, sharex=True, figsize=(6, 3), constrained_layout=True)

# want bins aligned to have .1s in the center
rating_bins = list(
    np.linspace(
        0.95,
        10.05,
        92,
    )
)
ax.set_xticks(np.linspace(1, 10, 10))
ax.set_yticks(np.linspace(0, 0.035, 15), minor=True)
ax.set_ylim((0, 0.035))


# Plot histograms. Weights give 1/n weight to each bar, so histogram plots
# the proportion of each series that has that rating. Idea from: https://stackoverflow.com/a/51477080
ax.hist(
    train_df["averageRating"],
    bins=rating_bins,
    label="Training data",
    alpha=1 / 3,
    weights=np.ones(len(train_df)) / len(train_df),
)
ax.hist(
    val_df["averageRating"],
    bins=rating_bins,
    label="Validation data",
    alpha=1 / 3,
    weights=np.ones(len(val_df)) / len(val_df),
)
ax.hist(
    test_df["averageRating"],
    bins=rating_bins,
    label="Testing data",
    alpha=1 / 3,
    weights=np.ones(len(test_df)) / len(test_df),
)

ax.set_ylabel("Proportion")
ax.set_xlabel("IMDb Rating")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.grid(visible=True, which="both", linestyle="--", axis="y")

ax.legend()

fig.savefig(out_dir / "ratings.png", dpi=300)
