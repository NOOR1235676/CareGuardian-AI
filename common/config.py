"""
Configuration loader.

Settings live in config.json next to the program (or the project root).
Any key missing from config.json falls back to the defaults below, so the
file only needs the values you want to change.
"""
import copy
import json
import os
import sys

DEFAULTS = {
    "serial": {
        "port": "COM4",
        "baud": 115200,
    },
    "sensor": {
        "bed_zone_cm": [20, 100],      # presence zone (Section 11)
        "valid_range_cm": [2, 400],    # outside -> invalid reading
        "median_window": 5,            # median filter window (Section 17)
        "presence_window_s": 3.0,      # R1: presence within last 3 s
        "motion_norm_cm": 30.0,        # S_motion = min(|dd| / 30, 1)
        "fault_window_s": 5.0,         # > 50 % invalid in 5 s -> fault
        "fault_ratio": 0.5,
    },
    "thresholds": {
        "intent": 0.75,                # R1 / R5
        "gesture": 0.70,               # R2
        "gesture_min_s": 0.5,          # R2 valid pattern duration
        "gesture_max_s": 3.0,
        "fall_confirm": 0.70,          # R3
        "fall_suspect": 0.45,
        "inactivity_s": 120.0,         # R4 (demo value)
        "inactivity_std_cm": 2.0,      # R4 sensor condition
        "duplicate_window_s": 30.0,    # R6
    },
    "weights": {
        "pose": 0.6,
        "sensor": 0.4,
    },
    "gesture": {
        # proposal starts at 1.5 s; 2.0 s fits a full double push plus
        # the 0.4 s "hand away" check. Calibrate on recorded data.
        "window_s": 2.0,
        "step_s": 0.25,
        "refractory_s": 2.0,
        "model_path": "models/gesture_rf.joblib",
    },
    "voice": {
        "enabled": True,
        "model_size": "base",          # base or small (choose by latency)
        "compute_type": "int8",
        "language": None,              # None = auto-detect (ur / en)
        "record_seconds": 4.0,
    },
    "pose": {
        "enabled": True,
        "camera_index": 0,
        "model_path": "models/pose_landmarker_lite.task",
        "motion_threshold": 0.004,     # below this = "no movement"
        "preview": True,               # write a live preview frame
    },
    "audio": {
        "enabled": True,
    },
    "storage": {
        "db_path": "data/careguardian.db",
        "fallback_csv": "data/fallback_events.csv",
        "status_path": "data/live_status.json",
        "preview_path": "data/live_frame.jpg",
    },
    "api": {
        "host": "127.0.0.1",
        "port": 8000,
    },
}


def base_dir():
    """Folder that holds config.json, data/ and models/.

    For the PyInstaller executable this is the folder of the .exe,
    otherwise the project root.
    """
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve(path):
    """Turn a relative path from the config into an absolute path."""
    if os.path.isabs(path):
        return path
    return os.path.join(base_dir(), path)


def _merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path=None):
    cfg = copy.deepcopy(DEFAULTS)
    path = path or resolve("config.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            _merge(cfg, json.load(f))
    return cfg


def save_config(cfg, path=None):
    path = path or resolve("config.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
