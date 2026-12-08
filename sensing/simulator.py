"""
Simulated Arduino for working without hardware.

SimulatedBridge has the same interface as ArduinoBridge (start, stop,
send, online, stats, on_reading, on_connect), so the whole system can be
run and demonstrated without the UNO:

    python careguardian_core.py --simulate

gesture_window() also generates synthetic gesture recordings. These are
ONLY for testing the code pipeline; the real gesture model must be
trained on data recorded from the real sensor.
"""
import random
import threading
import time

from sensing.serial_bridge import CMD_RE

BASELINE_CM = 70.0      # patient in bed, nothing in front of the sensor
GESTURES = ["single_push", "double_push", "hold", "triple_wave", "none"]


def _dip(t, start, length, depth):
    """Smooth approach-and-retreat of the hand (0 outside the dip)."""
    if t < start or t > start + length:
        return 0.0
    x = (t - start) / length          # 0..1
    # trapezoid: in 30 %, hold 40 %, out 30 %
    if x < 0.3:
        return depth * x / 0.3
    if x > 0.7:
        return depth * (1 - x) / 0.3
    return depth


def gesture_profile(label, rng, base=None):
    """Return a function f(t) -> distance for one gesture (t in s)."""
    if base is None:
        base = BASELINE_CM + rng.uniform(-8, 8)
    depth = base - rng.uniform(25, 40)        # hand comes to 25-40 cm
    s = rng.uniform(0.0, 0.25)                # start jitter

    if label == "single_push":
        ln = rng.uniform(0.6, 0.9)
        dips = [(s, ln, depth)]
    elif label == "double_push":
        ln = rng.uniform(0.35, 0.5)
        gap = rng.uniform(0.1, 0.25)
        dips = [(s, ln, depth), (s + ln + gap, ln, depth)]
    elif label == "hold":
        dips = [(s, rng.uniform(1.6, 2.2), depth)]
    elif label == "triple_wave":
        ln = rng.uniform(0.22, 0.32)
        gap = rng.uniform(0.05, 0.12)
        small = depth * rng.uniform(0.55, 0.8)
        dips = [(s + i * (ln + gap), ln, small) for i in range(3)]
    else:  # none: small body movement only
        dips = [(rng.uniform(0, 1.0), rng.uniform(0.5, 1.0),
                 rng.uniform(0, 6))]

    def f(t):
        d = base - sum(_dip(t, *dp) for dp in dips)
        return d + rng.gauss(0, 0.8)
    f.baseline = base
    return f


def gesture_window(label, window_s=2.0, hz=10, rng=None):
    """Synthetic sample: ([(t, cm), ...], baseline_cm)."""
    rng = rng or random.Random()
    f = gesture_profile(label, rng)
    n = int(window_s * hz)
    out = []
    for i in range(n):
        t = i / hz
        if rng.random() < 0.02:               # occasional NO_ECHO
            continue
        out.append((t, round(f(t), 1)))
    return out, round(f.baseline + rng.gauss(0, 0.5), 1)


class SimulatedBridge:
    """Drop-in replacement for ArduinoBridge."""

    def __init__(self, auto_scenario=True, seed=None):
        self.port = "SIMULATOR"
        self.rng = random.Random(seed)
        self.auto_scenario = auto_scenario
        self.stats = {"distance": 0, "no_echo": 0, "ack": 0, "bad_cmd": 0,
                      "malformed": 0, "disconnects": 0}
        self.on_reading = None
        self.on_connect = None
        self.led_modes = [0, 0, 0, 0]
        self.buzzer = 0
        self.last_valid = 0.0
        self._online = False
        self._queue = []               # pending scripted events
        self._active = None            # (profile_fn, start_t, length)
        self._absent_until = 0.0
        self._offline_until = 0.0
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()

    # ---------- same API as ArduinoBridge ----------
    @property
    def online(self):
        return self._online

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def send(self, cmd):
        if not CMD_RE.match(cmd):
            raise ValueError("Invalid command: " + repr(cmd))
        if not self._online:
            return False
        parts = cmd.split(",")
        if parts[0] == "L":
            self.led_modes[int(parts[1]) - 1] = int(parts[2])
        elif parts[0] == "B":
            self.buzzer = int(parts[1])
        elif parts[0] == "A":
            self.led_modes = [0, 0, 0, 0]
            self.buzzer = 0
        if parts[0] != "P":
            self.stats["ack"] += 1
        return True

    # ---------- scenario control ----------
    def trigger(self, event):
        """Queue an event: a gesture name, 'fall', 'leave' or 'unplug'."""
        with self._lock:
            self._queue.append(event)

    def _start_event(self, event, now):
        if event in GESTURES:
            f = gesture_profile(event, self.rng, base=BASELINE_CM)
            length = 2.6 if event == "hold" else 1.8
            self._active = (f, now, length)
        elif event == "fall":
            # sudden big change then nobody in the zone for a while
            self._absent_until = now + 8.0
        elif event == "leave":
            self._absent_until = now + 15.0
        elif event == "unplug":
            self._offline_until = now + 4.0

    def _auto_next(self):
        r = self.rng.random()
        if r < 0.75:
            return self.rng.choice(GESTURES[:4])
        if r < 0.9:
            return "fall"
        return "leave"

    def _run(self):
        next_auto = time.time() + 5.0
        connected_once = False
        while not self._stop.is_set():
            now = time.time()

            if now < self._offline_until:
                if self._online:
                    self._online = False
                    self.stats["disconnects"] += 1
                time.sleep(0.1)
                continue
            if not self._online:
                self._online = True
                self.led_modes = [0, 0, 0, 0]   # a real UNO resets
                self.buzzer = 0
                if self.on_connect and connected_once:
                    self.on_connect()
                connected_once = True

            with self._lock:
                if self._queue and self._active is None \
                        and now >= self._absent_until:
                    self._start_event(self._queue.pop(0), now)
            if self.auto_scenario and now >= next_auto \
                    and self._active is None and now >= self._absent_until:
                self.trigger(self._auto_next())
                next_auto = now + self.rng.uniform(10, 18)

            # produce one reading
            if now < self._absent_until:
                cm = None if self.rng.random() < 0.5 else \
                    round(self.rng.uniform(150, 260), 1)
            elif self._active:
                f, t0, length = self._active
                cm = round(f(now - t0), 1)
                if now - t0 > length:
                    self._active = None
            else:
                cm = round(BASELINE_CM + self.rng.gauss(0, 0.6), 1)

            self.last_valid = now
            if cm is None:
                self.stats["no_echo"] += 1
            else:
                self.stats["distance"] += 1
            if self.on_reading:
                self.on_reading(cm, int(now * 1000) % 10**9)
            time.sleep(0.1)
