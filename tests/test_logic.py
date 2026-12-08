"""
Automated tests (no hardware needed):  python -m pytest -q
"""
import random

import pytest

from actuation.controller import ActuatorController
from ai.gesture import (GESTURES, GestureDetector, GestureModel,
                        active_duration, feature_vector)
from ai.intent import IntentMatcher
from ai.pose import PoseScorer
from common.config import load_config
from fusion.engine import FusionEngine
from sensing.serial_bridge import ArduinoBridge
from sensing.signal import SensorState
from sensing.simulator import gesture_window
from storage.db import EventStore, confirmation_ratio

CFG = load_config()


def sensor(**kw):
    base = {"distance_cm": 65.0, "present": True, "delta_cm": 0.5,
            "presence_lost": False, "std_cm": 3.0, "hardware_online": True,
            "sensor_fault": False}
    base.update(kw)
    return base


# ---------------- intent ----------------
@pytest.mark.parametrize("text,intent", [
    ("Mujhe paani chahiye", "water"),
    ("مجھے پانی چاہیے", "water"),
    ("मुझे पानी चाहिए", "water"),
    ("I am hungry", "food"),
    ("khana le aao", "food"),
    ("please call the nurse", "nurse"),
    ("madad karo", "urgent"),
    ("nurse help me", "urgent"),          # urgent wins (R5)
    ("I am in pain", "none"),             # 'pain' is not 'pani'
    ("good morning", "none"),
])
def test_intent(text, intent):
    assert IntentMatcher().match(text)[0] == intent


# ---------------- fusion rules ----------------
def test_r1_voice_with_presence():
    d = FusionEngine(CFG).evaluate("voice", "water", 0.9, sensor())
    assert d.decision == "REQUEST" and d.actuator_command == "L,1,1"


def test_r1b_voice_without_presence_then_confirm_by_repeat():
    f = FusionEngine(CFG)
    d1 = f.decide("voice", "food", 0.9, sensor(present=False), now=100)
    assert d1.decision == "REQUEST_UNVERIFIED" and not d1.alert
    d2 = f.decide("voice", "food", 0.9, sensor(present=False), now=105)
    assert d2.decision == "REQUEST" and d2.alert and d2.led == 2


def test_low_confidence_voice_rejected():
    d = FusionEngine(CFG).evaluate("voice", "water", 0.5, sensor())
    assert d.decision == "REJECTED" and not d.alert


def test_r5_urgent_always_priority_1():
    f = FusionEngine(CFG)
    d = f.evaluate("voice", "urgent", 0.8, sensor(present=False))
    assert d.decision == "URGENT" and d.priority == 1 and not d.verified


def test_r2_gesture_needs_valid_sensor_pattern():
    f = FusionEngine(CFG)
    ok = f.evaluate("gesture", "single_push", 0.9, sensor(),
                    extra={"request": "water", "active_s": 0.8})
    too_long = f.evaluate("gesture", "single_push", 0.9, sensor(),
                          extra={"request": "water", "active_s": 5.0})
    assert ok.decision == "REQUEST" and too_long.decision == "REJECTED"


def test_r3_fall_needs_ai_and_sensor_agreement():
    f = FusionEngine(CFG)
    pose_only = f.evaluate("pose", "fall", 1.0, sensor(delta_cm=0))
    sensor_only = f.evaluate("pose", "fall", 0.0,
                             sensor(delta_cm=60, presence_lost=True))
    both = f.evaluate("pose", "fall", 0.9, sensor(delta_cm=40))
    assert pose_only.decision == "SUSPECTED_FALL"      # R <= 0.6
    assert sensor_only.decision == "LOG_ONLY"          # R <= 0.4
    assert both.decision == "CONFIRMED_FALL"
    assert both.fused_score == pytest.approx(0.6 * 0.9 + 0.4 * 1.0)
    assert both.actuator_command == "L,4,3;B,1"


def test_r4_inactivity_needs_still_sensor():
    f = FusionEngine(CFG)
    still = f.evaluate("pose", "inactivity", 1.0, sensor(std_cm=0.8))
    moving = f.evaluate("pose", "inactivity", 1.0, sensor(std_cm=6.0))
    assert still.decision == "INACTIVITY" and moving.decision == "LOG_ONLY"


def test_r6_duplicates_merged_and_forget_after_ack():
    f = FusionEngine(CFG)
    a = f.decide("voice", "water", 0.9, sensor(), now=0)
    a.event_id = 1
    b = f.decide("voice", "water", 0.9, sensor(), now=10)
    assert b.decision == "DUPLICATE" and not b.alert
    f.forget("water")
    c = f.decide("voice", "water", 0.9, sensor(), now=12)
    assert c.decision == "REQUEST"


def test_degraded_mode_when_hardware_offline():
    d = FusionEngine(CFG).evaluate("voice", "water", 0.9,
                                   sensor(hardware_online=False))
    assert d.decision == "REQUEST_UNVERIFIED"
    assert d.extra.get("degraded_mode")


# ---------------- sensor evidence ----------------
def test_sensor_presence_delta_and_fault():
    s = SensorState(CFG)
    for i in range(20):
        s.add(60.0, t=i * 0.1)
    snap = s.snapshot(now=1.9)
    assert snap.present and snap.delta_cm < 1 and not snap.sensor_fault
    for i in range(20, 60):
        s.add(None, t=i * 0.1)               # NO_ECHO
    assert s.snapshot(now=5.9).sensor_fault


def test_median_filter_removes_spike():
    s = SensorState(CFG)
    for i, d in enumerate([60, 61, 300, 60, 61]):
        s.add(d, t=i * 0.1)
    assert s.latest() < 70


# ---------------- gesture model ----------------
def _dataset(n, seed):
    rng = random.Random(seed)
    X, y = [], []
    for label in GESTURES:
        for _ in range(n):
            samples, base = gesture_window(label, rng=rng)
            X.append(feature_vector(samples, base))
            y.append(label)
    return X, y


def test_gesture_pipeline_on_synthetic_data():
    X, y = _dataset(30, 1)
    model = GestureModel().fit(X, y)
    rng = random.Random(99)
    correct = 0
    for label in GESTURES:
        for _ in range(10):
            samples, base = gesture_window(label, rng=rng)
            correct += model.predict(samples, base)[0] == label
    assert correct / 50 >= 0.9


def test_gesture_complete_waits_for_second_push():
    # first push finished only 0.2 s ago -> not complete yet
    samples = [(i / 10, 70 if i < 3 or i > 8 else 40) for i in range(11)]
    assert not GestureDetector.gesture_complete(samples, 70)
    samples += [((11 + i) / 10, 70) for i in range(5)]
    assert GestureDetector.gesture_complete(samples, 70)


def test_active_duration():
    samples = [(i / 10, 70 if i < 5 or i > 12 else 40) for i in range(20)]
    assert 0.5 <= active_duration(samples, 70) <= 1.0


# ---------------- pose scorer ----------------
def _landmarks(angle_deg, hip_y):
    import math
    lm = [(0.5, 0.5, 1.0)] * 33
    dx = 0.2 * math.sin(math.radians(angle_deg))
    dy = 0.2 * math.cos(math.radians(angle_deg))
    lm = list(lm)
    lm[11] = lm[12] = (0.5 + dx, hip_y - dy, 1.0)
    lm[23] = lm[24] = (0.5, hip_y, 1.0)
    return lm


def test_pose_fall_and_upright():
    p = PoseScorer()
    t = 0.0
    for _ in range(15):                       # standing still
        r = p.update(_landmarks(5, 0.5), t)
        t += 0.1
    assert r["posture"] == "upright" and r["fall_score"] < 0.2
    for k in range(6):                        # rapid fall
        r = p.update(_landmarks(20 + k * 14, 0.5 + k * 0.06), t)
        t += 0.1
    assert r["posture"] == "lying" and r["fall_score"] >= 0.7


def test_pose_not_visible_pauses_alerts():
    r = PoseScorer().update(None, 0)
    assert not r["person_visible"] and r["fall_score"] == 0


def test_pose_inactivity():
    p = PoseScorer(inactivity_s=3)
    for i in range(40):
        r = p.update(_landmarks(80, 0.7), i * 0.1)
    assert r["inactive"]


# ---------------- actuation ----------------
class FakeBridge:
    def __init__(self):
        self.sent = []

    def send(self, cmd):
        self.sent.append(cmd)
        return True


def test_led_shows_most_severe_alert_and_clears():
    b = FakeBridge()
    c = ActuatorController(b)
    c.activate(1, 4, 2)                       # suspected fall: slow
    c.activate(2, 4, 3, buzzer=True)          # confirmed fall: fast
    assert c.state()["leds"][3] == 3 and c.state()["buzzer"] == 1
    c.clear(2)
    assert c.state()["leds"][3] == 2 and c.state()["buzzer"] == 0
    c.clear(1)
    assert b.sent[-2:] == ["L,4,0", "B,0"] or c.state()["leds"][3] == 0


# ---------------- storage ----------------
def test_storage_events_ack_and_analytics(tmp_path):
    st = EventStore(str(tmp_path / "t.db"))
    f = FusionEngine(CFG)
    d = f.decide("voice", "water", 0.9, sensor())
    eid = st.log_event(d)
    for i in range(12):
        st.add_reading(60.0 + i)
    st.flush()
    assert st.count_decisions() == 1
    assert len(st.query("SELECT * FROM sensor_readings")) == 12
    st.acknowledge(eid, "false_alarm")
    assert st.pending_alerts() == []
    ratio = confirmation_ratio(st)
    assert ratio[0]["false_alarm"] == 1
    st.close()


# ---------------- serial protocol parsing ----------------
def test_bridge_parses_protocol_lines():
    b = ArduinoBridge("COMX")
    got = []
    b.on_reading = lambda cm, ms: got.append(cm)
    for line in ["D,23.4,1500", "E,NO_ECHO", "K,L,1,1", "OK", "O_ECHO",
                 "garbage", "E,BAD_CMD"]:
        b._handle(line)
    assert got == [23.4, None]
    assert b.stats["ack"] == 1 and b.stats["malformed"] == 2
    assert b.stats["bad_cmd"] == 1


def test_bridge_rejects_invalid_commands():
    with pytest.raises(ValueError):
        ArduinoBridge("COMX").send("L,9,9")
