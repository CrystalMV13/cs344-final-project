import pickle
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import tensorflow as tf

DATE = "2026-11-14"
SEED = 0
rng = np.random.default_rng(SEED)

# Number of background samples to get, used to perturb test samples for Shapley
BACKGROUND_SAMPLES = 10000

# Number of test samples to compute Shapley values for.
TEST_SAMPLES = 20000

data_dir = Path("data")
featurized_dir = data_dir / "featurized" / DATE
out_dir = Path(__file__).parent

train_df = pd.read_csv(featurized_dir / "train.csv", index_col="tconst")

model_dir = Path("models/main")
model = tf.keras.models.load_model(model_dir / "model.keras")

with (model_dir / "categories.txt").open() as file:
    category_labels = [line.strip() for line in file]

with (model_dir / "features.txt").open() as file:
    features = [line.strip() for line in file]

features_to_drop = list(set(train_df) - set(features))

X_train = train_df.drop(columns=features_to_drop)

# Doing this gets them in the correct order
feature_names = list(X_train.columns)

with (out_dir / "explanation.pkl").open("rb") as file:
    explanation = pickle.load(file)

shap_values = explanation.values


shap.summary_plot(
    shap_values,
    explanation.data,
    feature_names=explanation.feature_names,
    max_display=10,
    class_names=explanation.output_names,
    class_inds="original",  # show classes in correct order
    plot_type="bar",
)
plt.savefig(out_dir / "summary.png", dpi=300)


fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
for i in range(len(category_labels)):
    ax = axes.flat[i]
    shap.plots.beeswarm(explanation[:, :, i], ax=ax, plot_size=None, show=False)
    ax.set_title(category_labels[i])

fig.savefig(out_dir / "beeswarms.png", dpi=300)
