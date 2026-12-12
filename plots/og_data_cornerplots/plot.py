import warnings
from pathlib import Path

import corner
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATE = "2026-11-14"

data_dir = Path("data")
raw_dir = data_dir / "raw" / DATE
featurized_dir = data_dir / "featurized" / DATE

out_dir = Path(__file__).parent

columns_to_cornerplot = [
    "isAdult",
    "startYear",
    "runtimeMinutes",
    "numVotes",
    "averageRating",
]

og_basics = pd.read_csv(
    raw_dir / "title.basics.tsv.gz",
    index_col="tconst",
    delimiter="\t",
    na_values=[r"\N"],
    low_memory=False,
)

og_ratings = pd.read_csv(
    raw_dir / "title.ratings.tsv.gz",
    index_col="tconst",
    delimiter="\t",
    na_values=[r"\N"],
    low_memory=False,
)

og_data = og_basics.join(og_ratings)

nice_data_titles = {
    "train": "Training data",
    "val": "Validation data",
    "test": "Testing data",
}

# Need to manually impute data, since corner.py can't handle NaN values. Reading twice isn't expensive
train_df = pd.read_csv(featurized_dir / "train.csv", index_col="tconst")
og_data_train_subset = og_data.loc[train_df.index, columns_to_cornerplot]
# Annoying game show has genre in this column, so recast as float (no longer in dataset)
og_data_train_subset["runtimeMinutes"] = og_data_train_subset["runtimeMinutes"].astype(float)
train_means = og_data_train_subset.mean()

for data_type in ("train", "val", "test"):
    data = pd.read_csv(featurized_dir / f"{data_type}.csv", index_col="tconst")
    og_data_subset = og_data.loc[data.index, columns_to_cornerplot]

    # Annoying game show has genre in this column, so recast as float (no longer in dataset)
    og_data_subset["runtimeMinutes"] = og_data_subset["runtimeMinutes"].astype(float)

    # Manual imputation
    og_data_subset.fillna(train_means, inplace=True)

    fig = plt.figure(constrained_layout=True, figsize=(5, 5))

    fig = corner.corner(
        og_data_subset,
        labels=og_data_subset.columns,
        # some of the data have large outliers. Except show full averageRating and isAdult
        range=[(-0.1, 1.1)]
        + [
            (np.percentile(og_data_subset[column], 1), np.percentile(og_data_subset[column], 99))
            for column in columns_to_cornerplot
        ][1:-1]
        + [(1, 10)],
        label_kwargs={"size": "x-large"},
    )

    fig.suptitle(nice_data_titles[data_type], fontsize="xx-large")

    fig.savefig(out_dir / f"{data_type}.png", dpi=300)
