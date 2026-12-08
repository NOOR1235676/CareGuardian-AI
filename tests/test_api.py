"""API tests (no hardware needed):  python -m pytest -q"""
import os

import pytest
from fastapi.testclient import TestClient

from api.main import app, cfg
from common.config import resolve

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_decide_fall_confirmed():
    r = client.post("/decide", json={
        "source": "pose", "ai_label": "fall", "ai_confidence": 0.9,
        "sensor": {"delta_cm": 40, "present": True}})
    body = r.json()
    assert r.status_code == 200
    assert body["decision"] == "CONFIRMED_FALL"
    assert body["actuator_command"] == "L,4,3;B,1"


def test_decide_invalid_source_returns_422():
    r = client.post("/decide", json={
        "source": "radar", "ai_label": "x", "ai_confidence": 0.5,
        "sensor": {}})
    assert r.status_code == 422


def test_voice_rejects_non_wav():
    r = client.post("/infer/voice",
                    files={"file": ("a.mp3", b"123", "audio/mpeg")})
    assert r.status_code == 415


@pytest.mark.skipif(not os.path.exists(resolve(cfg["gesture"]["model_path"])),
                    reason="gesture model not trained yet")
def test_infer_gesture():
    window = [70, 70, 69, 62, 50, 40, 36, 36, 40, 52, 64, 70,
              70, 70, 70, 71, 70, 70, 70, 70]
    r = client.post("/infer/gesture",
                    json={"distances_cm": window, "baseline_cm": 70})
    assert r.status_code == 200
    assert r.json()["gesture"] in ("single_push", "double_push", "hold",
                                   "triple_wave", "none")


def test_events():
    r = client.get("/events?limit=3")
    assert r.status_code == 200 and isinstance(r.json(), list)
