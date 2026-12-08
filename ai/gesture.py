"""
Ultrasonic hand-gesture recognition (Random Forest, trained by the team).

A gesture sample is a short window (default 1.5 s) of (t, distance_cm)
readings. Features follow Section 10 of the proposal: min, max, mean,
variance of distance, number of approach-retreat cycles, peak velocity
and duration of the hand near the sensor.

Classes and the request each one raises:
    single_push -> water      double_push -> food
    hold        -> nurse      triple_wave -> urgent      none -> nothing
"""
import os
import time

import numpy as np

GESTURES = ["single_push", "double_push", "hold", "triple_wave", "none"]
GESTURE_TO_REQUEST = {
    "single_push": "water",
    "double_push": "food",
    "hold": "nurse",
    "triple_wave": "urgent",
}
FEATURE_NAMES = [
    "min", "max", "mean", "var", "range", "cycles",
    "peak_velocity", "near_duration", "near_fraction", "n_valid",
]
NEAR_DROP_CM = 12.0     # hand counted as "near" this much below baseline


def extract_features(samples, baseline=None):
    """samples: list of (t, cm) with valid readings only.

    baseline: resting distance measured just BEFORE the window (needed
    for 'hold', where the hand is near for the whole window). If not
    given, the 90th percentile of the window is used.
    """
    if len(samples) < 3:
        return dict.fromkeys(FEATURE_NAMES, 0.0) | {"n_valid": len(samples)}
    t = np.array([s[0] for s in samples], dtype=float)
    d = np.array([s[1] for s in samples], dtype=float)
    t = t - t[0]

    if baseline is None:
        baseline = float(np.percentile(d, 90))
    # distances relative to the resting distance, so the model works
    # for different bed / sensor positions
    rel = d - baseline
    near = rel < -NEAR_DROP_CM

    # approach-retreat cycles = number of separate "near" segments
    cycles = int(np.sum(near[1:] & ~near[:-1]) + (1 if near[0] else 0))

    dt = np.diff(t)
    dt[dt <= 0] = 0.1
    velocity = np.abs(np.diff(d) / dt)

    near_time = float(np.sum(dt[near[:-1]])) if len(dt) else 0.0
    return {
        "min": float(rel.min()),
        "max": float(rel.max()),
        "mean": float(rel.mean()),
        "var": float(d.var()),
        "range": float(d.max() - d.min()),
        "cycles": float(cycles),
        "peak_velocity": float(velocity.max()) if len(velocity) else 0.0,
        "near_duration": near_time,
        "near_fraction": float(near.mean()),
        "n_valid": float(len(d)),
    }


def feature_vector(samples, baseline=None):
    f = extract_features(samples, baseline)
    return [f[name] for name in FEATURE_NAMES]


class GestureModel:
    def __init__(self, model=None):
        self.model = model

    @property
    def loaded(self):
        return self.model is not None

    @classmethod
    def load(cls, path):
        import joblib
        return cls(joblib.load(path))

    def save(self, path):
        import joblib
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump(self.model, path)

    @staticmethod
    def new_classifier():
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=200, max_depth=None,
                                      min_samples_leaf=2,
                                      class_weight="balanced",
                                      random_state=42)

    def fit(self, X, y):
        self.model = self.new_classifier()
        self.model.fit(X, y)
        return self

    def predict(self, samples, baseline=None):
        """Return (gesture, probability) for one window of readings."""
        x = np.array([feature_vector(samples, baseline)])
        proba = self.model.predict_proba(x)[0]
        i = int(np.argmax(proba))
        return str(self.model.classes_[i]), round(float(proba[i]), 2)

    def feature_importance(self):
        return dict(zip(FEATURE_NAMES,
                        self.model.feature_importances_.round(3).tolist()))


class GestureDetector:
    """Runs the model on a sliding window of the live distance stream."""

    def __init__(self, model, cfg):
        g = cfg["gesture"]
        self.model = model
        self.window_s = float(g["window_s"])
        self.step_s = float(g["step_s"])
        self.refractory_s = float(g["refractory_s"])
        self.threshold = float(cfg["thresholds"]["gesture"])
        self._last_run = 0.0
        self._last_emit = 0.0
        self._armed = True     # False until the hand has moved away

    def update(self, sensor, now=None):
        """Call often. Returns (gesture, prob, samples) or None."""
        now = time.time() if now is None else now
        if now - self._last_run < self.step_s:
            return None
        self._last_run = now
        if now - self._last_emit < self.refractory_s:
            return None
        samples = sensor.raw_window(self.window_s, now)
        if len(samples) < int(self.window_s * 10 * 0.6):
            return None                       # too many missing readings
        baseline = self.baseline(sensor, now)
        if not self._armed:
            # after a detection, wait until the hand has left (otherwise
            # the hand moving away after a hold looks like a push)
            ref = baseline if baseline is not None else \
                float(np.percentile([d for _, d in samples], 90))
            recent = [d for t, d in samples if now - t <= 0.6]
            if recent and all(d >= ref - NEAR_DROP_CM / 2 for d in recent):
                self._armed = True
            return None
        if not self.gesture_complete(samples, baseline):
            return None
        gesture, prob = self.model.predict(samples, baseline)
        if gesture == "none" or prob < self.threshold:
            return None
        self._last_emit = now
        self._armed = False
        return gesture, prob, samples, baseline

    @staticmethod
    def gesture_complete(samples, baseline, away_s=0.4, hold_s=1.2):
        """Only classify a finished gesture, so that e.g. the first push
        of a double push is not reported as a single push:
          * the hand moved near and has been away again for >= 0.4 s, or
          * the hand has stayed near for >= 1.2 s (hold).
        """
        if baseline is None:
            baseline = float(np.percentile([d for _, d in samples], 90))
        near = [d < baseline - NEAR_DROP_CM for _, d in samples]
        if not any(near):
            return False
        t_end = samples[-1][0]
        tail = [n for (t, _), n in zip(samples, near) if t_end - t < away_s]
        if tail and not any(tail):
            return True
        held = [n for (t, _), n in zip(samples, near) if t_end - t < hold_s]
        return len(held) >= 3 and all(held)

    def baseline(self, sensor, now):
        """Resting distance: median of the 10 s BEFORE the window."""
        older = [d for t, d in sensor.window(10.0, now)
                 if now - t > self.window_s]
        if len(older) < 5:
            return None
        return float(np.median(older))


def active_duration(samples, baseline=None, move_cm=5.0):
    """Duration of the movement pattern in seconds (sensor check, R2):
    from the first to the last reading that differs from the resting
    distance by more than move_cm."""
    if not samples:
        return 0.0
    if baseline is None:
        baseline = float(np.percentile([d for _, d in samples], 90))
    moving = [t for t, d in samples if abs(d - baseline) > move_cm]
    if len(moving) < 2:
        return 0.0
    return round(moving[-1] - moving[0] + 0.1, 2)
