"""
Model Training Script
-----------------------
Trains a simple regression model mapping image features to
hemoglobin values, and a classifier mapping Hb value to condition
label. Run this once (or in CI) to produce hb_model.pkl and
condition_model.pkl from patient_records.csv.

Usage:
    python train_model.py
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = os.environ.get("DATA_PATH", "patient_records.csv")
FEATURE_ORDER = [
    "r_mean", "g_mean", "b_mean",
    "h_mean", "s_mean", "v_mean",
    "redness_index", "intensity_std",
]


def _load_or_generate_data() -> pd.DataFrame:
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)

    print(f"{DATA_PATH} not found — generating synthetic training data for CI/demo use.")
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame({
        "r_mean": rng.uniform(80, 200, n),
        "g_mean": rng.uniform(60, 180, n),
        "b_mean": rng.uniform(60, 180, n),
        "h_mean": rng.uniform(0, 30, n),
        "s_mean": rng.uniform(50, 200, n),
        "v_mean": rng.uniform(80, 220, n),
    })
    df["redness_index"] = df["r_mean"] / (df["g_mean"] + df["b_mean"])
    df["intensity_std"] = rng.uniform(10, 60, n)
    df["hemoglobin"] = 8.0 + (df["redness_index"] - 1.0) * 6.0 + rng.normal(0, 0.5, n)
    df["hemoglobin"] = df["hemoglobin"].clip(4.0, 17.0)
    return df


def main():
    df = _load_or_generate_data()

    X = df[FEATURE_ORDER]
    y = df["hemoglobin"]

    hb_model = LinearRegression()
    hb_model.fit(X, y)
    with open("hb_model.pkl", "wb") as f:
        pickle.dump(hb_model, f)
    print("Saved hb_model.pkl")

    def label_from_hb(hb):
        if hb >= 12.0:
            return "Normal"
        elif hb >= 10.0:
            return "Mild Anemia"
        elif hb >= 7.0:
            return "Moderate Anemia"
        return "Severe Anemia"

    hb_values = np.array(y).reshape(-1, 1)
    labels = [label_from_hb(v) for v in y]
    condition_model = DecisionTreeClassifier(max_depth=3)
    condition_model.fit(hb_values, labels)
    with open("condition_model.pkl", "wb") as f:
        pickle.dump(condition_model, f)
    print("Saved condition_model.pkl")


if __name__ == "__main__":
    main()
