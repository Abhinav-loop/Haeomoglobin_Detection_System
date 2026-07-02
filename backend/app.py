"""
Hemoglobin Detection System - Backend API
------------------------------------------
Flask REST API that accepts a patient name + eye (conjunctiva) image,
runs it through the image-processing + ML pipeline, and returns a
predicted hemoglobin level and anemia condition classification.
"""

import os
import logging
from flask import Flask, request, jsonify
from flask_cors import CORS

from ml_model import predict_hemoglobin, predict_condition
from image_processing import extract_features_from_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = os.environ.get("UPLOAD_FOLDER", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/health", methods=["GET"])
def health_check():
    """Used by Docker/CI/load balancer health checks."""
    return jsonify({"status": "ok", "service": "hemoglobin-detection-backend"}), 200


@app.route("/api/analyze", methods=["POST"])
def analyze():
    patient_name = request.form.get("patient_name", "").strip()
    image_file = request.files.get("eye_image")

    if not patient_name:
        return jsonify({"error": "patient_name is required"}), 400

    if not image_file or image_file.filename == "":
        return jsonify({"error": "eye_image file is required"}), 400

    if not allowed_file(image_file.filename):
        return jsonify({"error": "unsupported file type, use png/jpg/jpeg"}), 400

    try:
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], image_file.filename)
        image_file.save(save_path)

        features = extract_features_from_image(save_path)
        hb_value = predict_hemoglobin(features)
        condition = predict_condition(hb_value)

        response = {
            "patient_name": patient_name,
            "predicted_hemoglobin_g_dl": round(hb_value, 1),
            "condition_status": condition["label"],
            "precautions": condition["precautions"],
            "prescription": condition["prescription"],
        }
        logger.info("Analysis complete for %s -> %s", patient_name, condition["label"])
        return jsonify(response), 200

    except Exception as exc:  # noqa: BLE001
        logger.exception("Analysis failed")
        return jsonify({"error": "internal processing error", "detail": str(exc)}), 500

    finally:
        if os.path.exists(save_path):
            os.remove(save_path)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
