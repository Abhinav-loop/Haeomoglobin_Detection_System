"""
Image Processing Module
------------------------
Extracts conjunctiva pallor / color-intensity features from an eye
image that correlate with hemoglobin concentration.
"""

import cv2
import numpy as np


def extract_features_from_image(image_path: str) -> dict:
    """
    Loads an eye image and extracts color-based features from the
    conjunctiva region (approximated here as the central band of
    the image after cropping out obvious background).

    Returns a dict of features consumed by ml_model.predict_hemoglobin.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image at {image_path}")

    image = cv2.resize(image, (300, 300))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Focus on center region to approximate conjunctiva area
    h, w, _ = image.shape
    cx1, cx2 = int(w * 0.25), int(w * 0.75)
    cy1, cy2 = int(h * 0.25), int(h * 0.75)
    roi = image[cy1:cy2, cx1:cx2]
    roi_hsv = hsv[cy1:cy2, cx1:cx2]

    b_mean, g_mean, r_mean = cv2.mean(roi)[:3]
    h_mean, s_mean, v_mean = cv2.mean(roi_hsv)[:3]

    # Redness index: a simple proxy correlated with blood/hemoglobin
    # concentration in mucosal tissue (higher = more red/pink).
    redness_index = r_mean / (g_mean + b_mean + 1e-6)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    intensity_std = float(np.std(gray))

    return {
        "r_mean": float(r_mean),
        "g_mean": float(g_mean),
        "b_mean": float(b_mean),
        "h_mean": float(h_mean),
        "s_mean": float(s_mean),
        "v_mean": float(v_mean),
        "redness_index": float(redness_index),
        "intensity_std": intensity_std,
    }
