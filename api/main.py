"""
CareGuardian AI - FastAPI inference service (Section 14).

Start from the project root:
    uvicorn api.main:app --host 127.0.0.1 --port 8000
Interactive documentation: http://127.0.0.1:8000/docs

Models are loaded on first use. If a model or library is not available,
the endpoint returns a JSON error with an HTTP status code (Section 17).
"""
import json
import os
import tempfile
import time
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from ai.gesture import GESTURE_TO_REQUEST, GestureModel, active_duration
from common.config import load_config, resolve
from fusion.engine import FusionEngine
from storage.db import EventStore

cfg = load_config()
app = FastAPI(title="CareGuardian AI API", version="1.0",
              description="AI inference and decision service for the "
                          "CareGuardian AI patient-assistance prototype.")

_models = {"voice": None, "pose": None, "gesture": None}
_fusion = FusionEngine(cfg)


def _store():
    return EventStore(resolve(cfg["storage"]["db_path"]),
                      resolve(cfg["storage"]["fallback_csv"]))


def _gesture_model():
    if _models["gesture"] is None:
        path = resolve(cfg["gesture"]["model_path"])
        if not os.path.exists(path):
            raise HTTPException(503, "Gesture model not found - train it "
                                     "with: python -m ai.train_gesture")
        _models["gesture"] = GestureModel.load(path)
    return _models["gesture"]


def _voice_model():
    if _models["voice"] is None:
        try:
            from ai.voice import VoiceRecognizer
            v = cfg["voice"]
            _models["voice"] = VoiceRecognizer(
                v["model_size"], v["compute_type"], v["language"],
                cfg["thresholds"]["intent"]).load()
        except Exception as e:
            raise HTTPException(503, f"Voice model not available: {e}")
    return _models["voice"]


def _pose_model():
    if _models["pose"] is None:
        try:
            from ai.pose import PoseEstimator
            _models["pose"] = PoseEstimator(
                resolve(cfg["pose"]["model_path"]), video=False)
        except Exception as e:
            raise HTTPException(503, f"Pose model not available: {e}")
    return _models["pose"]


# ---------- request / response schemas ----------
class GestureRequest(BaseModel):
    distances_cm: List[float] = Field(
        ..., description="Distance window at 10 Hz (about 2 s = 20 values)",
        examples=[[70, 70, 60, 45, 38, 38, 45, 60, 70, 70, 70, 70, 70, 70,
                   70, 70, 70, 70, 70, 70]])
    baseline_cm: Optional[float] = Field(
        None, description="Resting distance before the gesture")
    hz: float = 10.0


class SensorValues(BaseModel):
    distance_cm: Optional[float] = None
    present: bool = True
    delta_cm: float = 0.0
    presence_lost: bool = False
    std_cm: Optional[float] = None
    hardware_online: bool = True
    sensor_fault: bool = False


class DecideRequest(BaseModel):
    source: str = Field(..., examples=["voice"],
                        description="voice, gesture or pose")
    ai_label: str = Field(..., examples=["water"],
                          description="intent, gesture name, 'fall' or "
                                      "'inactivity'")
    ai_confidence: float = Field(..., ge=0, le=1, examples=[0.88])
    sensor: SensorValues
    gesture_active_s: Optional[float] = Field(
        None, description="Duration of the gesture pattern (gesture only)")


# ---------- endpoints ----------
@app.get("/health")
def health():
    status = {}
    path = resolve(cfg["storage"]["status_path"])
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                status = json.load(f)
        except (OSError, ValueError):
            status = {}
    fresh = status and time.time() - status.get("time", 0) < 5
    return {
        "status": "ok",
        "models_loaded": {k: v is not None for k, v in _models.items()},
        "gesture_model_file": os.path.exists(
            resolve(cfg["gesture"]["model_path"])),
        "core_monitor_running": bool(fresh),
        "arduino": (status.get("components", {}).get("arduino")
                    if fresh else "unknown"),
    }


@app.post("/infer/voice")
async def infer_voice(file: UploadFile = File(...,
                      description="16-bit PCM WAV file")):
    if not (file.filename or "").lower().endswith(".wav"):
        raise HTTPException(415, "Please upload a .wav file")
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    model = _voice_model()
    fd, path = tempfile.mkstemp(suffix=".wav")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return model.infer(path)
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        os.remove(path)


@app.post("/infer/pose")
async def infer_pose(file: UploadFile = File(...,
                     description="JPEG camera frame")):
    import numpy as np
    try:
        import cv2
    except ImportError as e:
        raise HTTPException(503, f"OpenCV not available: {e}")
    from ai.pose import single_frame_score
    data = await file.read()
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Could not decode the image")
    t0 = time.time()
    landmarks = _pose_model().detect(frame)
    res = single_frame_score(landmarks)
    res["latency_ms"] = int((time.time() - t0) * 1000)
    return res


@app.post("/infer/gesture")
def infer_gesture(req: GestureRequest):
    if len(req.distances_cm) < 5:
        raise HTTPException(422, "Need at least 5 distance values")
    samples = [(i / req.hz, d) for i, d in enumerate(req.distances_cm)
               if 2 <= d <= 400]
    t0 = time.time()
    gesture, prob = _gesture_model().predict(samples, req.baseline_cm)
    return {
        "gesture": gesture,
        "probability": prob,
        "request": GESTURE_TO_REQUEST.get(gesture),
        "active_s": active_duration(samples, req.baseline_cm),
        "latency_ms": int((time.time() - t0) * 1000),
    }


@app.post("/decide")
def decide(req: DecideRequest):
    if req.source not in ("voice", "gesture", "pose"):
        raise HTTPException(422, "source must be voice, gesture or pose")
    extra = {}
    if req.source == "gesture":
        extra = {"request": GESTURE_TO_REQUEST.get(req.ai_label),
                 "active_s": req.gesture_active_s}
    d = _fusion.evaluate(req.source, req.ai_label, req.ai_confidence,
                         req.sensor.model_dump(), extra=extra)
    return {
        "decision": d.decision,
        "priority": d.priority,
        "fused_score": d.fused_score,
        "actuator_command": d.actuator_command,
        "verified": d.verified,
        "rule": d.rule,
        "message": d.message,
    }


@app.get("/events")
def events(limit: int = Query(20, ge=1, le=500)):
    store = _store()
    try:
        return store.recent_events(limit)
    finally:
        store.close()
