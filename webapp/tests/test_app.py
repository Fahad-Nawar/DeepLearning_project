"""API tests: python -m pytest webapp/tests -q   (needs the model file in webapp/model/)"""
import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

WEBAPP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEBAPP))

from app import app  # noqa: E402

client = TestClient(app)
SAMPLE = WEBAPP / "static" / "samples" / "plan-1.webp"


def test_health_and_model_card():
    assert client.get("/api/health").json()["model_file"] is True
    card = client.get("/api/model").json()
    deployed = [r for r in card["test_results"] if r["deployed"]]
    assert len(deployed) == 1 and deployed[0]["model"] == "pretrained"
    assert card["export"]["placeholder"] is False


def test_index_and_static():
    assert "FloorPlan" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_analyze_sample():
    r = client.post("/api/analyze", files={"file": ("plan.webp", SAMPLE.read_bytes(), "image/webp")},
                    data={"long_side": "952"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["image_size"] == [952, 722]
    assert j["counts"]["walls"] > 10 and j["counts"]["rooms"] > 3
    assert j["suggested_m_per_px"] > 0
    assert abs(sum(j["coverage"].values()) - 1) < 1e-3
    assert len(r.content) < 4.5e6               # Vercel's response limit


def test_scale_is_applied():
    r = client.post("/api/analyze", files={"file": ("plan.webp", SAMPLE.read_bytes(), "image/webp")},
                    data={"long_side": "952", "m_per_px": "0.02"})
    room = r.json()["layout"]["rooms"][0]
    assert abs(room["area_m2"] - room["area_px"] * 0.02 ** 2) < 1e-3


def test_bad_inputs():
    assert client.post("/api/analyze", files={"file": ("x.png", b"not an image", "image/png")}).status_code == 400
    blank = cv2.imencode(".png", np.full((300, 300, 3), 255, np.uint8))[1].tobytes()
    assert client.post("/api/analyze", files={"file": ("b.png", blank, "image/png")}).status_code == 422
    r = client.post("/api/analyze", files={"file": ("plan.webp", SAMPLE.read_bytes(), "image/webp")},
                    data={"long_side": "99999"})
    assert r.status_code == 422
