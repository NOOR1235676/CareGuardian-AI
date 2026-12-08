"""
Sensor evidence from the HC-SR04 distance stream.

Turns raw readings (distance in cm, or None for E,NO_ECHO) into the
evidence the fusion engine needs (Section 11 and 17 of the proposal):
  * presence  - a filtered reading inside the bed zone in the last 3 s
  * delta_cm  - largest distance change within 1 s (|dd|), looking at
                the last 2 s
  * presence_lost - person was present recently but is gone now
  * std       - spread of the distance (used for inactivity, R4)
  * sensor_fault - more than 50 % invalid readings in the last 5 s
"""
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass, asdict


@dataclass
class SensorSnapshot:
    timestamp: float
    hardware_online: bool
    distance_cm: object        # latest filtered distance or None
    present: bool              # presence in bed zone within window
    delta_cm: float            # |dd| within last 1 s
    presence_lost: bool
    sensor_fault: bool
    invalid_ratio: float
    std_cm: object = None      # distance spread (inactivity, R4)

    def to_dict(self):
        return asdict(self)


class SensorState:
    def __init__(self, cfg):
        s = cfg["sensor"]
        self.zone_min, self.zone_max = s["bed_zone_cm"]
        self.valid_min, self.valid_max = s["valid_range_cm"]
        self.median_window = int(s["median_window"])
        self.presence_window = float(s["presence_window_s"])
        self.fault_window = float(s["fault_window_s"])
        self.fault_ratio = float(s["fault_ratio"])
        self.hardware_online = False

        self._lock = threading.Lock()
        self._raw = deque(maxlen=self.median_window)
        # (t, filtered_cm) for valid readings, ~60 s at 10 Hz
        self._filtered = deque(maxlen=600)
        # (t, raw_cm) for valid readings, ~10 s (gesture features)
        self._unfiltered = deque(maxlen=100)
        # (t, is_valid) for fault detection
        self._validity = deque(maxlen=600)

    # ---------- input ----------
    def add(self, distance_cm, t=None):
        """Add one reading. distance_cm=None means E,NO_ECHO."""
        t = time.time() if t is None else t
        valid = (distance_cm is not None
                 and self.valid_min <= distance_cm <= self.valid_max)
        with self._lock:
            self._validity.append((t, valid))
            if not valid:
                return None
            self._raw.append(distance_cm)
            self._unfiltered.append((t, distance_cm))
            filtered = statistics.median(self._raw)
            self._filtered.append((t, filtered))
            return filtered

    # ---------- queries ----------
    def _since(self, seconds, now):
        return [(t, d) for t, d in self._filtered if now - t <= seconds]

    def in_zone(self, d):
        return self.zone_min <= d <= self.zone_max

    def latest(self):
        with self._lock:
            return self._filtered[-1][1] if self._filtered else None

    def window(self, seconds, now=None):
        """Filtered (t, cm) readings from the last `seconds`."""
        now = time.time() if now is None else now
        with self._lock:
            return self._since(seconds, now)

    def raw_window(self, seconds, now=None):
        """Valid (t, cm) readings without the median filter.

        Gesture features use these so quick pushes are not smoothed away.
        """
        now = time.time() if now is None else now
        with self._lock:
            return [(t, d) for t, d in self._unfiltered
                    if now - t <= seconds]

    def present(self, now=None, window=None):
        now = time.time() if now is None else now
        window = self.presence_window if window is None else window
        with self._lock:
            return any(self.in_zone(d) for _, d in self._since(window, now))

    def delta(self, seconds=1.0, now=None):
        now = time.time() if now is None else now
        with self._lock:
            values = [d for _, d in self._since(seconds, now)]
        if len(values) < 2:
            return 0.0
        return max(values) - min(values)

    def max_delta(self, window=1.0, lookback=2.0, now=None):
        """Largest |dd| within any `window`-second span of the last
        `lookback` seconds (the fall check runs shortly after the event)."""
        now = time.time() if now is None else now
        with self._lock:
            pts = self._since(lookback, now)
        best = 0.0
        for i, (t0, _) in enumerate(pts):
            vals = [d for t, d in pts[i:] if t - t0 <= window]
            if len(vals) >= 2:
                best = max(best, max(vals) - min(vals))
        return best

    def std(self, seconds, now=None):
        now = time.time() if now is None else now
        with self._lock:
            values = [d for _, d in self._since(seconds, now)]
        if len(values) < 2:
            return None
        return statistics.pstdev(values)

    def coverage(self, seconds, now=None):
        """Fraction of `seconds` for which we have valid readings."""
        now = time.time() if now is None else now
        with self._lock:
            n = len(self._since(seconds, now))
        return min(1.0, n / max(1.0, seconds * 10.0))

    def invalid_ratio(self, now=None):
        now = time.time() if now is None else now
        with self._lock:
            recent = [v for t, v in self._validity
                      if now - t <= self.fault_window]
        if not recent:
            return 0.0
        return 1.0 - sum(recent) / len(recent)

    def snapshot(self, now=None, std_window_s=60.0):
        now = time.time() if now is None else now
        std = self.std(std_window_s, now)
        if std is not None and self.coverage(std_window_s, now) < 0.5:
            std = None              # not enough data to judge stillness
        present_now = self.present(now, window=1.0)
        present_recent = self.present(now)
        ratio = self.invalid_ratio(now)
        return SensorSnapshot(
            timestamp=now,
            hardware_online=self.hardware_online,
            distance_cm=self.latest(),
            present=present_recent,
            delta_cm=round(self.max_delta(1.0, 2.0, now), 1),
            presence_lost=present_recent and not present_now,
            sensor_fault=ratio > self.fault_ratio,
            invalid_ratio=round(ratio, 2),
            std_cm=None if std is None else round(std, 2),
        )
