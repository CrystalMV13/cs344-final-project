import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import tensorflow as tf

DATE = "2026-11-14"
SEED = 0
rng = np.random.default_rng(SEED)

# Number of background samples to get, used to perturb test samples for Shapley
BACKGROUND_SAMPLES = 10000

# Number of test samples to compute Shapley values for. None to use all.
TEST_SAMPLES = 20000

data_dir = Path("data")
featurized_dir = data_dir / "featurized" / DATE
out_dir = Path(__file__).parent

train_df = pd.read_csv(featurized_dir / "train.csv", index_col="tconst")
test_df = pd.read_csv(featurized_dir / "test.csv", index_col="tconst")

model_dir = Path("models/main")
model = tf.keras.models.load_model(model_dir / "model.keras")

with (model_dir / "categories.txt").open() as file:
    category_labels = [line.strip() for line in file]

with (model_dir / "features.txt").open() as file:
    features = [line.strip() for line in file]

features_to_drop = list(set(train_df) - set(features))

X_train = train_df.drop(columns=features_to_drop)
X_test = test_df.drop(columns=features_to_drop)

feature_names = list(X_train.columns)

background = (
    X_train.sample(n=BACKGROUND_SAMPLES, random_state=rng)
    if BACKGROUND_SAMPLES is not None
    else X_train
)
test_samples = (
    X_test.sample(n=TEST_SAMPLES, random_state=rng) if TEST_SAMPLES is not None else X_test
)

# shap_values have shape (num_samples, num_features, num_classes)
explainer = shap.DeepExplainer(model, background.values)
explanation = explainer(test_samples.values)

explanation.feature_names = feature_names
explanation.output_names = category_labels

with (out_dir / "explanation.pkl").open("wb") as file:
    pickle.dump(explanation, file)
