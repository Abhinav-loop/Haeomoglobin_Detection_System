"""
Basic tests exercised by the CI pipeline (see .github/workflows/ci-cd.yml).
Run locally with: pytest test_app.py
"""

import io
import numpy as np
import cv2
import pytest

from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def _fake_image_bytes():
    img = np.full((100, 100, 3), 150, dtype=np.uint8)
    success, buf = cv2.imencode(".png", img)
    assert success
    return io.BytesIO(buf.tobytes())


def test_health_check(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "ok"


def test_analyze_missing_name(client):
    data = {"eye_image": (_fake_image_bytes(), "eye.png")}
    resp = client.post("/api/analyze", data=data, content_type="multipart/form-data")
    assert resp.status_code == 400


def test_analyze_missing_image(client):
    resp = client.post("/api/analyze", data={"patient_name": "Aryan"})
    assert resp.status_code == 400


def test_analyze_success(client):
    data = {
        "patient_name": "Aryan",
        "eye_image": (_fake_image_bytes(), "eye.png"),
    }
    resp = client.post("/api/analyze", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    body = resp.get_json()
    assert "predicted_hemoglobin_g_dl" in body
    assert "condition_status" in body
