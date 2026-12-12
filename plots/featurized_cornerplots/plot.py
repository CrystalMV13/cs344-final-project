import warnings
from pathlib import Path

import corner
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATE = "2026-11-14"

data_dir = Path("data")
featurized_dir = data_dir / "featurized" / DATE

out_dir = Path(__file__).parent

nice_data_titles = {
    "train": "Training data",
    "val": "Validation data",
    "test": "Testing data",
}

columns_to_cornerplot = [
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

for data_type in ("train", "val", "test"):
    data = pd.read_csv(featurized_dir / f"{data_type}.csv", index_col="tconst")

    fig = corner.corner(
        data[columns_to_cornerplot],
        labels=columns_to_cornerplot,
        # some of the data have large outliers. Except show full averageRating and isAdult
        range=[(-0.1, 1.1)]
        + [
            (np.percentile(data[column], 1), np.percentile(data[column], 99))
            for column in columns_to_cornerplot
        ][1:-1]
        + [(1, 10)],
        label_kwargs={"size": "x-large"},
    )

    fig.suptitle(nice_data_titles[data_type], fontsize="xx-large")

    fig.savefig(out_dir / f"{data_type}.png", dpi=300)
