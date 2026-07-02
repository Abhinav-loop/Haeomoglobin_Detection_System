"""
ML Model Module
-----------------
Loads the trained regression model (hb_model.pkl) and condition
classifier (condition_model.pkl). Falls back to a simple heuristic
if model files are not present, so the API stays usable in dev/CI
environments without the trained artifacts.
"""

import os
import pickle
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MODEL_DIR = os.environ.get("MODEL_DIR", os.path.dirname(__file__))
HB_MODEL_PATH = os.path.join(MODEL_DIR, "hb_model.pkl")
CONDITION_MODEL_PATH = os.path.join(MODEL_DIR, "condition_model.pkl")

FEATURE_ORDER = [
    "r_mean", "g_mean", "b_mean",
    "h_mean", "s_mean", "v_mean",
    "redness_index", "intensity_std",
]


def _load_pickle(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    logger.warning("Model file not found at %s, using fallback heuristic", path)
    return None


_hb_model = _load_pickle(HB_MODEL_PATH)
_condition_model = _load_pickle(CONDITION_MODEL_PATH)


def predict_hemoglobin(features: dict) -> float:
    """Returns predicted hemoglobin level in g/dL."""
    vector = pd.DataFrame([[features[k] for k in FEATURE_ORDER]], columns=FEATURE_ORDER)

    if _hb_model is not None:
        return float(_hb_model.predict(vector)[0])

    # Fallback heuristic: redness_index scaled into a plausible Hb range
    redness = features["redness_index"]
    estimated = 8.0 + (redness - 1.0) * 6.0
    return float(np.clip(estimated, 4.0, 17.0))


def predict_condition(hb_value: float) -> dict:
    """
    Classifies hemoglobin level into a condition status with
    accompanying precautions and a sample prescription note.
    Uses the trained classifier if available, otherwise standard
    WHO-style reference thresholds.
    """
    if _condition_model is not None:
        label = _condition_model.predict(np.array([[hb_value]]))[0]
    else:
        if hb_value >= 12.0:
            label = "Normal"
        elif hb_value >= 10.0:
            label = "Mild Anemia"
        elif hb_value >= 7.0:
            label = "Moderate Anemia"
        else:
            label = "Severe Anemia"

    precautions_map = {
        "Normal": [
            "Maintain a balanced diet.",
            "Routine check-up recommended annually.",
        ],
        "Mild Anemia": [
            "Increase intake of iron-rich foods (spinach, red meat, lentils).",
            "Avoid drinking tea/coffee with meals.",
        ],
        "Moderate Anemia": [
            "Consult a doctor for iron supplements.",
            "Increase intake of iron-rich foods (spinach, red meat, lentils).",
            "Avoid drinking tea/coffee with meals.",
        ],
        "Severe Anemia": [
            "Seek immediate medical attention.",
            "Further lab testing (CBC) strongly recommended.",
        ],
    }

    prescription_map = {
        "Normal": "No medication required.",
        "Mild Anemia": "Ferrous Fumarate 210mg (1 tablet daily), Vitamin C 500mg.",
        "Moderate Anemia": "Ferrous Fumarate 210mg (1 tablet daily), Vitamin C 500mg.",
        "Severe Anemia": "Refer to physician; IV iron therapy or transfusion may be required.",
    }

    return {
        "label": label,
        "precautions": precautions_map.get(label, []),
        "prescription": prescription_map.get(label, "Consult a physician."),
    }
