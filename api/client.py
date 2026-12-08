"""
CareGuardian AI - API client (demonstrates every endpoint).

    python -m api.client                         # health, gesture, decide, events
    python -m api.client --wav clip.wav --jpg frame.jpg
    python -m api.client --url http://127.0.0.1:8000

Handles time-outs and error codes, with up to 3 retries (Section 17).
"""
import argparse
import json
import sys
import time

import requests

RETRIES = 3
TIMEOUT_S = 30


def call(method, url, **kwargs):
    for attempt in range(1, RETRIES + 1):
        try:
            r = requests.request(method, url, timeout=TIMEOUT_S, **kwargs)
            if r.status_code >= 500 and attempt < RETRIES:
                print(f"  server error {r.status_code}, retry {attempt}...")
                time.sleep(1)
                continue
            try:
                body = r.json()
            except ValueError:
                body = r.text
            return r.status_code, body
        except requests.Timeout:
            print(f"  time-out, retry {attempt}/{RETRIES}...")
        except requests.ConnectionError:
            print(f"  cannot connect, retry {attempt}/{RETRIES}...")
            time.sleep(1)
    return None, {"error": "API not reachable after 3 attempts"}


def show(title, status, body):
    print(f"\n=== {title} -> HTTP {status}")
    print(json.dumps(body, indent=2, ensure_ascii=False, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--wav", help="recorded audio clip (16-bit WAV)")
    ap.add_argument("--jpg", help="camera frame (JPEG)")
    args = ap.parse_args()
    base = args.url.rstrip("/")

    status, body = call("GET", f"{base}/health")
    show("GET /health", status, body)
    if status is None:
        sys.exit(1)

    window = [70, 70, 69, 62, 50, 40, 36, 36, 40, 52, 64, 70,
              70, 70, 70, 71, 70, 70, 70, 70]
    show("POST /infer/gesture", *call(
        "POST", f"{base}/infer/gesture",
        json={"distances_cm": window, "baseline_cm": 70}))

    show("POST /decide (voice water, patient present)", *call(
        "POST", f"{base}/decide",
        json={"source": "voice", "ai_label": "water", "ai_confidence": 0.88,
              "sensor": {"distance_cm": 65, "present": True,
                         "delta_cm": 1.2}}))
    show("POST /decide (pose fall + sudden distance change)", *call(
        "POST", f"{base}/decide",
        json={"source": "pose", "ai_label": "fall", "ai_confidence": 0.8,
              "sensor": {"distance_cm": 180, "present": True,
                         "delta_cm": 45, "presence_lost": True}}))

    if args.wav:
        with open(args.wav, "rb") as f:
            show("POST /infer/voice", *call(
                "POST", f"{base}/infer/voice",
                files={"file": (args.wav, f, "audio/wav")}))
    if args.jpg:
        with open(args.jpg, "rb") as f:
            show("POST /infer/pose", *call(
                "POST", f"{base}/infer/pose",
                files={"file": (args.jpg, f, "image/jpeg")}))

    show("GET /events?limit=5", *call("GET", f"{base}/events",
                                      params={"limit": 5}))
    # error handling demo: invalid input -> 422
    show("POST /decide with invalid source (expected error)", *call(
        "POST", f"{base}/decide",
        json={"source": "radar", "ai_label": "x", "ai_confidence": 0.5,
              "sensor": {}}))


if __name__ == "__main__":
    main()
