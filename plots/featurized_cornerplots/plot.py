import warnings
from pathlib import Path

import corner
import matplotlib.pyplot as plt  # pyright: ignore[reportUnusedImport]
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
        range=[
            (np.percentile(data[column], 1), np.percentile(data[column], 99))
            for column in columns_to_cornerplot
        ],
        label_kwargs={"size": "x-large"},
    )

    fig.suptitle(nice_data_titles[data_type], fontsize="xx-large")

    fig.savefig(out_dir / f"{data_type}.png", dpi=300)
