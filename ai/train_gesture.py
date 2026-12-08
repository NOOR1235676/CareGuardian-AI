"""
Train and evaluate the Random Forest gesture classifier.

    python -m ai.train_gesture                       # data/gestures.csv
    python -m ai.train_gesture --test-session S2     # held-out session
    python -m ai.train_gesture --synthetic           # pipeline test only

Train/test are split by recording SESSION (or by member if there is only
one session) to avoid data leakage (Section 18). Results are written to
data/results/: classification report, confusion matrix and feature
importance. The model is saved to models/gesture_rf.joblib.

--synthetic trains on simulated signals. That only proves the code
works; NEVER report those numbers - retrain on real recordings.
"""
import argparse
import os
import random

import numpy as np
import pandas as pd

from ai.gesture import GESTURES, GestureModel, feature_vector
from common.config import load_config, resolve


def make_synthetic(path, per_class=60, sessions=("S1", "S2"),
                   members=("eman", "iman", "muqaddas")):
    from sensing.simulator import gesture_window
    rng = random.Random(7)
    rows = []
    for session in sessions:
        for member in members:
            for label in GESTURES:
                for _ in range(per_class // len(members) + 1):
                    sid = f"{session}-{member}-{label}-{rng.randrange(10**9)}"
                    samples, base = gesture_window(label, rng=rng)
                    for t, cm in samples:
                        rows.append([session, member, label, sid, base, t, cm])
    df = pd.DataFrame(rows, columns=["session", "member", "label",
                                     "sample_id", "baseline_cm", "t", "cm"])
    df.to_csv(path, index=False)
    return path


def load_dataset(path):
    df = pd.read_csv(path)
    X, y, groups_session, groups_member = [], [], [], []
    for sid, g in df.groupby("sample_id", sort=False):
        g = g.sort_values("t")
        base = g["baseline_cm"].iloc[0]
        base = None if pd.isna(base) else float(base)
        samples = list(zip(g["t"].astype(float), g["cm"].astype(float)))
        X.append(feature_vector(samples, base))
        y.append(g["label"].iloc[0])
        groups_session.append(str(g["session"].iloc[0]))
        groups_member.append(str(g["member"].iloc[0]))
    return (np.array(X), np.array(y), np.array(groups_session),
            np.array(groups_member))


def split(y, sessions, members, test_session):
    if test_session:
        test = sessions == test_session
        how = f"held-out session {test_session}"
    elif len(set(sessions)) >= 2:
        last = sorted(set(sessions))[-1]
        test = sessions == last
        how = f"held-out session {last}"
    elif len(set(members)) >= 2:
        last = sorted(set(members))[-1]
        test = members == last
        how = f"held-out member {last}"
    else:
        from sklearn.model_selection import train_test_split
        idx = np.arange(len(y))
        _, te = train_test_split(idx, test_size=0.25, stratify=y,
                                 random_state=42)
        test = np.isin(idx, te)
        how = "random 25 % split (WARNING: record a 2nd session!)"
    return ~test, test, how


def main():
    from sklearn.metrics import (classification_report, confusion_matrix,
                                 f1_score)

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/gestures.csv")
    ap.add_argument("--test-session", default=None)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    data_path = resolve(args.data)
    if args.synthetic:
        data_path = resolve("data/gestures_synthetic.csv")
        make_synthetic(data_path)
        print("SYNTHETIC data generated - for pipeline testing only.")

    X, y, sessions, members = load_dataset(data_path)
    print(f"Samples: {len(y)}  per class:",
          dict(zip(*np.unique(y, return_counts=True))))

    train, test, how = split(y, sessions, members, args.test_session)
    print("Evaluation:", how)
    model = GestureModel().fit(X[train], y[train])
    pred = model.model.predict(X[test])

    labels = [g for g in GESTURES if g in set(y)]
    report = classification_report(y[test], pred, labels=labels, digits=3,
                                   zero_division=0)
    cm = confusion_matrix(y[test], pred, labels=labels)
    macro_f1 = f1_score(y[test], pred, labels=labels, average="macro",
                        zero_division=0)

    print(report)
    print("Confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(cm, index=labels, columns=labels))
    target = "PASS" if macro_f1 >= 0.85 else "FAIL"
    print(f"\nMacro F1 = {macro_f1:.3f}  (target >= 0.85, NFR-04) {target}")

    # final model on ALL data
    final = GestureModel().fit(X, y)
    model_path = resolve(cfg["gesture"]["model_path"])
    final.save(model_path)
    print("Model saved to", model_path)
    print("Feature importance:", final.feature_importance())

    out_dir = resolve("data/results")
    os.makedirs(out_dir, exist_ok=True)
    tag = "synthetic_" if args.synthetic else ""
    with open(os.path.join(out_dir, f"{tag}gesture_report.txt"), "w") as f:
        f.write(f"Evaluation: {how}\n\n{report}\n")
        f.write(f"Macro F1 = {macro_f1:.3f}\n")
        f.write(f"Feature importance: {final.feature_importance()}\n")
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        os.path.join(out_dir, f"{tag}gesture_confusion_matrix.csv"))
    print("Results saved to", out_dir)


if __name__ == "__main__":
    main()
