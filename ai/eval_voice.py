"""
Evaluate the voice pipeline on a labelled test set (TC-04, NFR-05).

Put recorded clips (16-bit WAV) in folders named by the true class:
    data/voice_test/water/*.wav
    data/voice_test/food/*.wav
    data/voice_test/nurse/*.wav
    data/voice_test/urgent/*.wav
    data/voice_test/none/*.wav       (speech that is not a request)

Then from the project root:
    python -m ai.eval_voice
    python -m ai.eval_voice --model small     # compare model sizes

Reports accuracy, per-class precision/recall, confusion matrix and
Whisper latency (median and 95th percentile). Target: >= 85 % on >= 80
utterances.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from ai.voice import VoiceRecognizer
from common.config import load_config, resolve

CLASSES = ["water", "food", "nurse", "urgent", "none"]


def main():
    from sklearn.metrics import classification_report, confusion_matrix

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/voice_test")
    ap.add_argument("--model", default=None, help="base / small")
    args = ap.parse_args()

    cfg = load_config()
    v = cfg["voice"]
    rec = VoiceRecognizer(args.model or v["model_size"], v["compute_type"],
                          v["language"], cfg["thresholds"]["intent"])
    print("Loading Whisper", rec.model_size, "...")
    rec.load()

    rows = []
    root = resolve(args.data)
    for label in CLASSES:
        for path in sorted(glob.glob(os.path.join(root, label, "*.wav"))):
            res = rec.infer(path)
            rows.append({"file": os.path.basename(path), "true": label,
                         "pred": res["intent"], "conf": res["confidence"],
                         "transcript": res["transcript"],
                         "language": res["language"],
                         "latency_ms": res["latency_ms"]})
            mark = "OK " if res["intent"] == label else "XX "
            print(mark, label, "->", res["intent"], "|", res["transcript"])
    if not rows:
        raise SystemExit(f"No WAV files found under {root}")

    df = pd.DataFrame(rows)
    labels = [c for c in CLASSES if c in set(df["true"]) | set(df["pred"])]
    acc = (df["true"] == df["pred"]).mean()
    print()
    print(classification_report(df["true"], df["pred"], labels=labels,
                                digits=3, zero_division=0))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(confusion_matrix(df["true"], df["pred"],
                                        labels=labels),
                       index=labels, columns=labels))
    lat = df["latency_ms"].to_numpy()
    print(f"\nAccuracy: {acc:.1%} on {len(df)} utterances "
          f"(target >= 85 % on >= 80) {'PASS' if acc >= 0.85 else 'FAIL'}")
    print(f"Whisper latency: median {np.median(lat):.0f} ms, "
          f"p95 {np.percentile(lat, 95):.0f} ms")

    out = resolve("data/results")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, f"voice_eval_{rec.model_size}.csv"),
              index=False)
    print("Details saved to", out)


if __name__ == "__main__":
    main()
