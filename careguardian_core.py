"""
CareGuardian AI - core monitor.

Connects the Arduino, gesture model, fusion engine, LED control, audio
acknowledgement and SQLite logger. Voice (Whisper) and pose (MediaPipe)
can run in the same process when their libraries are installed.

Run from the project root:
    python careguardian_core.py                     # Arduino on COM4
    python careguardian_core.py --voice --pose      # full system
    python careguardian_core.py --simulate          # no hardware needed

The Streamlit dashboard reads the same database and a live status file:
    streamlit run ui/dashboard.py

Packaged as CareGuardianCore.exe (deployment/build_exe.ps1); the .exe
contains everything except voice and pose (large dependencies).
"""
import argparse
import json
import os
import threading
import time

from actuation.audio import AudioAnnouncer
from actuation.controller import ActuatorController
from ai.gesture import (GESTURE_TO_REQUEST, GestureDetector, GestureModel,
                        active_duration)
from common.config import load_config, resolve
from fusion.engine import FusionEngine
from sensing.signal import SensorState
from storage.db import EventStore


class CoreMonitor:
    def __init__(self, cfg, simulate=False, voice=False, pose=False,
                 audio=True, auto_scenario=True):
        self.cfg = cfg
        self.simulate = simulate
        self.stop_event = threading.Event()
        self.lock = threading.Lock()

        st = cfg["storage"]
        self.store = EventStore(resolve(st["db_path"]),
                                resolve(st["fallback_csv"]))
        self.status_path = resolve(st["status_path"])
        self.preview_path = resolve(st["preview_path"])

        if simulate:
            from sensing.simulator import SimulatedBridge
            self.bridge = SimulatedBridge(auto_scenario=auto_scenario)
        else:
            from sensing.serial_bridge import ArduinoBridge
            self.bridge = ArduinoBridge(cfg["serial"]["port"],
                                        cfg["serial"]["baud"])
        self.sensor = SensorState(cfg)
        self.controller = ActuatorController(self.bridge)
        self.bridge.on_reading = self._on_reading
        self.bridge.on_connect = self._on_connect

        self.fusion = FusionEngine(cfg)
        self.audio = AudioAnnouncer(enabled=audio
                                    and cfg["audio"]["enabled"])

        self.gesture = None
        model_path = resolve(cfg["gesture"]["model_path"])
        if os.path.exists(model_path):
            self.gesture = GestureDetector(GestureModel.load(model_path), cfg)
        else:
            print("[core] no gesture model at", model_path,
                  "- gestures disabled (run: python -m ai.train_gesture)")

        self.use_voice = voice
        self.use_pose = pose
        self.active = {}               # event_id -> Decision (alerts)
        self.status = {
            "voice": None, "gesture": None, "pose": None, "decision": None,
            "components": {
                "arduino": "starting",
                "gesture_model": "loaded" if self.gesture else "missing",
                "microphone": "disabled", "camera": "disabled",
            },
            "warnings": [],
        }
        self._last_hw = None

    # ---------- callbacks ----------
    def _on_reading(self, cm, _ms):
        now = time.time()
        self.sensor.add(cm, now)
        self.store.add_reading(cm, now)

    def _on_connect(self):
        self.controller.resync()
        self.store.log("serial", "INFO", "Arduino connected")

    # ---------- decisions ----------
    def handle(self, source, label, confidence, extra=None,
               t_input=None):
        snap = self.sensor.snapshot().to_dict()
        d = self.fusion.decide(source, label, confidence, snap,
                               extra=extra)
        if t_input:
            d.latency_ms = int((time.time() - t_input) * 1000)
        d.event_id = self.store.log_event(d)
        if d.alert:
            self.controller.activate(d.event_id, d.led, d.led_mode,
                                     d.buzzer)
            with self.lock:
                self.active[d.event_id] = d
            self.audio.say(d.category if d.category in
                           ("water", "food", "nurse", "urgent", "fall",
                            "inactivity") else d.message)
        elif d.decision == "REQUEST_UNVERIFIED":
            self.audio.say("confirm")
        elif d.decision == "REJECTED" and source == "voice":
            self.audio.say("repeat")
        print(f"[decision] {d.rule:<4} {d.decision:<18} {source:<7} "
              f"{label}:{confidence:.2f} -> {d.message}"
              + (f" (id {d.event_id})" if d.event_id else ""))
        with self.lock:
            self.status["decision"] = {
                k: v for k, v in d.to_dict().items() if k != "extra"}
        return d

    def _check_acks(self):
        with self.lock:
            ids = list(self.active)
        if not ids:
            return
        q = ",".join("?" * len(ids))
        for row in self.store.query(
                f"SELECT id, ack_status FROM events WHERE id IN ({q})", ids):
            if row["ack_status"] == "acknowledged":
                with self.lock:
                    d = self.active.pop(row["id"], None)
                self.controller.clear(row["id"])
                if d:
                    self.fusion.forget(d.category)
                print(f"[core] alert {row['id']} acknowledged - LED off")

    # ---------- voice ----------
    def _voice_loop(self):
        try:
            from ai.voice import VoiceRecognizer, listen_utterances
            v = self.cfg["voice"]
            rec = VoiceRecognizer(v["model_size"], v["compute_type"],
                                  v["language"],
                                  self.cfg["thresholds"]["intent"])
            print("[voice] loading Whisper", v["model_size"], "...")
            rec.load()
        except Exception as e:
            self._component("microphone", f"error: {e}")
            return

        def on_utt(audio, t_end):
            res = rec.infer(audio)
            with self.lock:
                self.status["voice"] = res | {"time": time.time()}
            print(f"[voice] '{res['transcript']}' -> {res['intent']} "
                  f"({res['confidence']}) {res['latency_ms']} ms")
            if res["transcript"]:
                self.handle("voice", res["intent"], res["confidence"],
                            t_input=t_end)

        while not self.stop_event.is_set():
            try:
                self._component("microphone", "online")
                listen_utterances(on_utt, self.stop_event)
            except Exception as e:
                self._component("microphone", f"offline: {e}")
                self.store.log("voice", "ERROR", str(e))
                self.stop_event.wait(5)

    # ---------- pose ----------
    def _pose_loop(self):
        try:
            import cv2
            from ai.pose import PoseEstimator, PoseScorer, draw
            p = self.cfg["pose"]
            est = PoseEstimator(resolve(p["model_path"]))
            scorer = PoseScorer(self.cfg["thresholds"]["inactivity_s"],
                                p["motion_threshold"])
        except Exception as e:
            self._component("camera", f"error: {e}")
            return

        cap, last_preview, fall_armed, last_fall = None, 0.0, True, 0.0
        pending = None
        frames, t_fps = 0, time.time()
        while not self.stop_event.is_set():
            if cap is None or not cap.isOpened():
                cap = cv2.VideoCapture(p["camera_index"])
                if not cap.isOpened():
                    self._component("camera", "offline")
                    self.stop_event.wait(5)
                    continue
            ok, frame = cap.read()
            if not ok:
                self._component("camera", "offline (read failed)")
                self.store.log("pose", "WARNING", "camera read failed")
                cap.release()
                cap = None
                continue
            lm = est.detect(frame)
            res = scorer.update(lm)
            frames += 1
            fps = frames / max(1e-6, time.time() - t_fps)
            if time.time() - t_fps > 5:
                frames, t_fps = 0, time.time()
            self._component("camera", "online" if res["person_visible"]
                            else "online (no person visible)")
            with self.lock:
                self.status["pose"] = res | {"fps": round(fps, 1)}

            # fall: when the score rises, collect its peak for 1 s, then
            # evaluate once together with the sensor evidence
            now = time.time()
            score = res["fall_score"]
            if pending is None and score >= 0.4 and fall_armed \
                    and now - last_fall > 5:
                pending = [now, score]
            elif pending is not None:
                pending[1] = max(pending[1], score)
                if now - pending[0] >= 1.0:
                    self.handle("pose", "fall", pending[1],
                                t_input=pending[0])
                    fall_armed, last_fall, pending = False, now, None
            if score < 0.2:
                fall_armed = True
            if res["inactive"]:
                self.handle("pose", "inactivity", 1.0)
                scorer.reset_inactivity()

            if p["preview"] and now - last_preview > 0.5:
                last_preview = now
                draw(frame, lm, [f"{res['posture']}  fall "
                                 f"{res['fall_score']:.2f}"])
                tmp = self.preview_path + ".tmp.jpg"
                cv2.imwrite(tmp, frame)
                os.replace(tmp, self.preview_path)
        if cap is not None:
            cap.release()
        est.close()

    # ---------- status ----------
    def _component(self, name, state):
        with self.lock:
            self.status["components"][name] = state

    def _write_status(self):
        snap = self.sensor.snapshot().to_dict()
        warnings = []
        if not self.bridge.online:
            warnings.append("Hardware offline - AI-only degraded mode, "
                            "alerts marked unverified")
        elif snap["sensor_fault"]:
            warnings.append("Sensor fault: more than 50 % invalid readings")
        with self.lock:
            st = dict(self.status)
            st["components"] = dict(self.status["components"])
            st["active_alerts"] = len(self.active)
        st.update({
            "time": time.time(),
            "simulate": self.simulate,
            "port": getattr(self.bridge, "port", None),
            "sensor": snap,
            "actuators": self.controller.state(),
            "bridge_stats": dict(self.bridge.stats),
            "warnings": warnings,
        })
        st["components"]["arduino"] = "online" if self.bridge.online \
            else "offline"
        os.makedirs(os.path.dirname(self.status_path), exist_ok=True)
        tmp = self.status_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(st, f, default=str)
        os.replace(tmp, self.status_path)

    # ---------- main loop ----------
    def run(self, duration=None):
        self.bridge.start()
        self.store.log("core", "INFO",
                       "started" + (" (simulator)" if self.simulate else ""))
        threads = []
        if self.use_voice:
            threads.append(threading.Thread(target=self._voice_loop,
                                            daemon=True))
        if self.use_pose:
            threads.append(threading.Thread(target=self._pose_loop,
                                            daemon=True))
        for t in threads:
            t.start()

        t_start = time.time()
        last_status = last_ack = 0.0
        try:
            while not self.stop_event.is_set():
                now = time.time()
                hw = self.bridge.online
                self.sensor.hardware_online = hw
                if hw != self._last_hw:
                    self.store.log("serial", "INFO" if hw else "WARNING",
                                   "Arduino online" if hw else
                                   "Hardware offline")
                    print("[core] Arduino", "ONLINE" if hw else "OFFLINE")
                    self._last_hw = hw

                if self.gesture and hw:
                    res = self.gesture.update(self.sensor, now)
                    if res:
                        g, prob, samples, base = res
                        with self.lock:
                            self.status["gesture"] = {
                                "gesture": g, "probability": prob,
                                "time": now}
                        self.handle("gesture", g, prob, extra={
                            "request": GESTURE_TO_REQUEST.get(g),
                            "active_s": active_duration(samples, base)},
                            t_input=now)

                if now - last_ack > 1.0:
                    last_ack = now
                    self._check_acks()
                if now - last_status > 0.5:
                    last_status = now
                    self._write_status()
                if duration and now - t_start > duration:
                    break
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("\n[core] stopping...")
        finally:
            self.stop_event.set()
            self.controller.clear_all()
            self.bridge.stop()
            self.store.log("core", "INFO", "stopped")
            self.store.close()
            if os.path.exists(self.preview_path):
                os.remove(self.preview_path)   # no video kept (NFR-09)


def main():
    ap = argparse.ArgumentParser(description="CareGuardian AI core monitor")
    ap.add_argument("--simulate", action="store_true",
                    help="run without hardware (simulated Arduino)")
    ap.add_argument("--voice", action="store_true",
                    help="enable Whisper voice requests")
    ap.add_argument("--pose", action="store_true",
                    help="enable camera fall / inactivity monitoring")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--port", help="override serial port, e.g. COM5")
    ap.add_argument("--duration", type=float, default=None,
                    help="stop after N seconds (tests)")
    args = ap.parse_args()

    cfg = load_config()
    if args.port:
        cfg["serial"]["port"] = args.port
    print("CareGuardian AI core monitor - Ctrl+C to stop")
    CoreMonitor(cfg, simulate=args.simulate, voice=args.voice,
                pose=args.pose, audio=not args.no_audio).run(args.duration)


if __name__ == "__main__":
    main()
