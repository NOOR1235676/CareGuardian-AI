"""
Record labelled gesture samples from the real HC-SR04 sensor.

Run from the project root (Arduino connected, Serial Monitor closed):
    python -m ai.record_gestures --member eman --session S1 --samples 40

For every sample the script shows READY, measures the resting distance
for 0.6 s, then shows GO. Perform the gesture right after GO; recording
lasts gesture.window_s (2.0 s). Samples are appended to
data/gestures.csv, so you can stop (Ctrl+C) and continue later.

Proposal target: >= 40 samples per class per member, in >= 2 sessions
(e.g. S1 in the morning, S2 later), so one session can be the test set.
"""
import argparse
import csv
import os
import statistics
import time
import uuid

from ai.gesture import GESTURES
from common.config import load_config, resolve
from sensing.serial_bridge import ArduinoBridge

HOW_TO = {
    "single_push": "move your hand towards the sensor ONCE and back",
    "double_push": "push towards the sensor TWICE quickly",
    "hold": "bring your hand near and HOLD it there (until STOP)",
    "triple_wave": "wave quickly THREE times in front of the sensor",
    "none": "do nothing / small natural movement only",
}


def collect(bridge, seconds):
    out = []
    t0 = time.time()

    def on_reading(cm, _ms):
        if cm is not None and 2 <= cm <= 400:
            out.append((round(time.time() - t0, 3), cm))

    bridge.on_reading = on_reading
    time.sleep(seconds)
    bridge.on_reading = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--classes", nargs="*", default=GESTURES)
    ap.add_argument("--out", default="data/gestures.csv")
    args = ap.parse_args()

    cfg = load_config()
    window = float(cfg["gesture"]["window_s"])
    out_path = resolve(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    new_file = not os.path.exists(out_path)

    bridge = ArduinoBridge(cfg["serial"]["port"], cfg["serial"]["baud"])
    bridge.start()
    t_wait = time.time()
    while not bridge.online and time.time() - t_wait < 15:
        time.sleep(0.1)
    if not bridge.online:
        raise SystemExit("Arduino not reachable.")

    with open(out_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["session", "member", "label", "sample_id",
                        "baseline_cm", "t", "cm"])
        try:
            for label in args.classes:
                print()
                print("=" * 50)
                print(f"CLASS: {label.upper()}  ->  {HOW_TO[label]}")
                input("Press Enter to start this class...")
                for i in range(1, args.samples + 1):
                    print(f"  [{label} {i}/{args.samples}] READY...",
                          end="", flush=True)
                    rest = collect(bridge, 0.6)
                    vals = [d for _, d in rest]
                    baseline = statistics.median(vals) if vals else ""
                    print(" GO!", end="", flush=True)
                    samples = collect(bridge, window)
                    print(" STOP", f"({len(samples)} readings)")
                    if len(samples) < window * 10 * 0.6:
                        print("     too few valid readings, sample skipped")
                        continue
                    sid = uuid.uuid4().hex[:8]
                    for t, cm in samples:
                        w.writerow([args.session, args.member, label, sid,
                                    baseline, t, cm])
                    f.flush()
                    time.sleep(1.0)
        except KeyboardInterrupt:
            print("\nStopped. Samples recorded so far are saved.")
        finally:
            bridge.stop()
    print("Saved to", out_path)


if __name__ == "__main__":
    main()
