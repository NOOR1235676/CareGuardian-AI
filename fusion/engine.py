"""
Rule-based fusion engine (Section 11 of the proposal).

Every decision uses BOTH an AI output and sensor evidence:

  R1  voice request   intent >= 0.75 AND presence in last 3 s -> request
  R1b voice, no presence                          -> unverified, confirm
  R2  gesture         prob >= 0.70 AND valid pattern in bed zone,
                      active 0.5-3 s                          -> request
  R3  fall            R = 0.6 * P_fall + 0.4 * S_motion
                      S_motion = min(|dd| / 30 cm, 1)  (1 if presence lost)
                      R >= 0.70 confirmed (P1) | >= 0.45 suspected (P2)
  R4  inactivity      pose still for T s AND distance std < 2 cm (P3)
  R5  urgent voice    "help / madad / emergency" >= 0.75 -> P1 always,
                      "verified" or "location unverified"
  R6  housekeeping    duplicates within 30 s merged; acknowledgement
                      turns the LED off

If the Arduino is offline, the system runs AI-only (degraded mode) and
marks requests as unverified (Section 17).
"""
import itertools
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

CATEGORY_LED = {"water": 1, "food": 2, "nurse": 3, "urgent": 4}
REQUEST_PRIORITY = {"urgent": 1, "nurse": 2, "water": 3, "food": 3}

# LED modes (firmware): 0 off, 1 on, 2 slow blink, 3 fast blink
LED_ON, LED_SLOW, LED_FAST = 1, 2, 3


@dataclass
class Decision:
    timestamp: float
    source: str                     # voice / gesture / pose
    ai_label: str
    ai_confidence: float
    decision: str                   # see DECISIONS below
    category: Optional[str] = None  # water / food / nurse / urgent / fall ...
    priority: Optional[int] = None  # 1 = highest
    fused_score: Optional[float] = None
    distance_cm: Optional[float] = None
    delta_cm: Optional[float] = None
    verified: bool = True
    led: Optional[int] = None
    led_mode: Optional[int] = None
    buzzer: bool = False
    alert: bool = False             # True -> raises an alert
    message: str = ""
    rule: str = ""
    latency_ms: Optional[int] = None
    event_id: Optional[int] = None
    extra: dict = field(default_factory=dict)

    @property
    def actuator_command(self):
        cmds = []
        if self.led and self.led_mode:
            cmds.append(f"L,{self.led},{self.led_mode}")
        if self.buzzer:
            cmds.append("B,1")
        return ";".join(cmds)

    def to_dict(self):
        d = asdict(self)
        d["actuator_command"] = self.actuator_command
        return d


DECISIONS = ["REQUEST", "REQUEST_UNVERIFIED", "URGENT", "CONFIRMED_FALL",
             "SUSPECTED_FALL", "INACTIVITY", "LOG_ONLY", "REJECTED",
             "DUPLICATE"]


class FusionEngine:
    def __init__(self, cfg):
        th = cfg["thresholds"]
        self.t_intent = th["intent"]
        self.t_gesture = th["gesture"]
        self.g_min, self.g_max = th["gesture_min_s"], th["gesture_max_s"]
        self.t_confirm = th["fall_confirm"]
        self.t_suspect = th["fall_suspect"]
        self.inact_std = th["inactivity_std_cm"]
        self.dup_window = th["duplicate_window_s"]
        self.w_pose = cfg["weights"]["pose"]
        self.w_sensor = cfg["weights"]["sensor"]
        self.motion_norm = cfg["sensor"]["motion_norm_cm"]
        self._recent = {}            # dedup key -> (time, Decision)
        self._ids = itertools.count(1)

    # ---------- helpers ----------
    def s_motion(self, sensor):
        if sensor.get("presence_lost"):
            return 1.0
        return min(abs(sensor.get("delta_cm") or 0.0) / self.motion_norm,
                   1.0)

    def fused_score(self, p_fall, sensor):
        return round(self.w_pose * p_fall
                     + self.w_sensor * self.s_motion(sensor), 3)

    @staticmethod
    def _base(source, label, conf, sensor, now):
        return Decision(timestamp=now, source=source, ai_label=label,
                        ai_confidence=round(float(conf), 3),
                        decision="LOG_ONLY",
                        distance_cm=sensor.get("distance_cm"),
                        delta_cm=sensor.get("delta_cm"))

    # ---------- stateless rules (also used by POST /decide) ----------
    def evaluate(self, source, label, confidence, sensor, now=None,
                 extra=None):
        """sensor: dict from SensorSnapshot.to_dict()."""
        now = time.time() if now is None else now
        extra = extra or {}
        d = self._base(source, label, confidence, sensor, now)
        hw = sensor.get("hardware_online", True) and \
            not sensor.get("sensor_fault", False)
        present = bool(sensor.get("present")) and hw

        if source == "voice":
            if label == "urgent" and confidence >= self.t_intent:
                d.rule = "R5"
                d.decision, d.category, d.priority = "URGENT", "urgent", 1
                d.alert, d.verified = True, present
                d.led, d.led_mode, d.buzzer = 4, LED_ON, True
                d.message = ("Emergency request" if present else
                             "Emergency request - location unverified")
            elif label in CATEGORY_LED and confidence >= self.t_intent:
                d.category = label
                d.priority = REQUEST_PRIORITY[label]
                if present:
                    d.rule = "R1"
                    d.decision, d.alert = "REQUEST", True
                    d.led, d.led_mode = CATEGORY_LED[label], LED_ON
                    d.message = f"{label.capitalize()} request"
                else:
                    d.rule = "R1b"
                    d.decision, d.verified = "REQUEST_UNVERIFIED", False
                    d.message = (f"{label.capitalize()} request - "
                                 "unverified, please confirm")
            else:
                d.rule = "R1"
                d.decision = "REJECTED"
                d.message = "Low-confidence speech - please repeat"

        elif source == "gesture":
            request = extra.get("request")
            active_s = extra.get("active_s")
            pattern_ok = (present and active_s is not None
                          and self.g_min <= active_s <= self.g_max)
            if request and confidence >= self.t_gesture and pattern_ok:
                d.rule = "R2"
                d.decision, d.alert = "REQUEST", True
                d.category = request
                d.priority = REQUEST_PRIORITY[request]
                d.led, d.led_mode = CATEGORY_LED[request], LED_ON
                if request == "urgent":
                    d.decision, d.buzzer = "URGENT", True
                d.message = f"{request.capitalize()} request (gesture)"
            else:
                d.rule = "R2"
                d.decision = "REJECTED"
                d.message = "Gesture not confirmed by sensor pattern"

        elif source == "pose" and label == "fall":
            r = self.fused_score(confidence, sensor)
            d.rule, d.fused_score, d.category = "R3", r, "fall"
            if r >= self.t_confirm:
                d.decision, d.priority, d.alert = "CONFIRMED_FALL", 1, True
                d.led, d.led_mode, d.buzzer = 4, LED_FAST, True
                d.message = "Confirmed fall"
            elif r >= self.t_suspect:
                d.decision, d.priority, d.alert = "SUSPECTED_FALL", 2, True
                d.led, d.led_mode = 4, LED_SLOW
                d.message = "Suspected fall - please verify"
            else:
                d.decision = "LOG_ONLY"
                d.message = "Fall score below threshold"

        elif source == "pose" and label == "inactivity":
            std = sensor.get("std_cm")
            d.rule, d.category = "R4", "inactivity"
            if present and std is not None and std < self.inact_std:
                d.decision, d.priority, d.alert = "INACTIVITY", 3, True
                d.led, d.led_mode = 4, LED_SLOW
                d.message = "Prolonged inactivity"
            else:
                d.decision = "LOG_ONLY"
                d.message = "Inactivity not confirmed by sensor"

        if not hw:
            d.extra["degraded_mode"] = True
        return d

    # ---------- stateful wrapper: R6 duplicates ----------
    def decide(self, source, label, confidence, sensor, now=None,
               extra=None):
        now = time.time() if now is None else now
        d = self.evaluate(source, label, confidence, sensor, now, extra)
        if d.alert or d.decision == "REQUEST_UNVERIFIED":
            key = (d.category, d.decision)
            prev = self._recent.get(key)
            if prev and now - prev[0] <= self.dup_window and \
                    d.decision == "REQUEST_UNVERIFIED":
                # R1b: repeating the request counts as confirmation
                c = self.confirm(d, now)
                c.extra["confirms"] = prev[1].event_id
                del self._recent[key]
                self._recent[(c.category, c.decision)] = (now, c)
                return c
            if prev and now - prev[0] <= self.dup_window:
                d.rule = "R6"
                d.extra["duplicate_of"] = prev[1].event_id
                d.decision, d.alert = "DUPLICATE", False
                d.led = d.led_mode = None
                d.buzzer = False
                d.message = "Duplicate merged"
            else:
                self._recent[key] = (now, d)
        return d

    def forget(self, category):
        """After acknowledgement a new request may alert again."""
        for key in [k for k in self._recent if k[0] == category]:
            del self._recent[key]

    def confirm(self, d, now=None):
        """Caregiver/patient confirmed an unverified request (R1b)."""
        now = time.time() if now is None else now
        c = Decision(**{k: v for k, v in asdict(d).items()})
        c.timestamp = now
        c.decision, c.alert, c.verified = "REQUEST", True, False
        c.led, c.led_mode = CATEGORY_LED[c.category], LED_ON
        c.rule = "R1b"
        c.message = f"{c.category.capitalize()} request (confirmed)"
        return c
