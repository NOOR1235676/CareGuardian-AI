"""
Fall and inactivity monitoring from MediaPipe Pose landmarks.

PoseEstimator  - runs the pretrained MediaPipe Pose Landmarker (BlazePose)
                 on camera frames and returns 33 landmarks.
PoseScorer     - rule-based temporal features (Section 10):
                   torso angle, hip height, motion energy
                 -> fall score P_fall (0..1), posture, inactivity flag.

Note: new MediaPipe versions removed the old mp.solutions.pose API, so
this uses the Tasks API (PoseLandmarker). The model file
(pose_landmarker_lite.task, ~5 MB) downloads automatically on first use.

Quick test from the project root (opens the webcam, press q to quit):
    python -m ai.pose
"""
import math
import os
import time
import urllib.request
from collections import deque

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "pose_landmarker/pose_landmarker_lite/float16/latest/"
             "pose_landmarker_lite.task")

# landmark indices (BlazePose)
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_ANKLE, R_ANKLE = 27, 28
MOTION_POINTS = [NOSE, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST,
                 L_HIP, R_HIP, L_ANKLE, R_ANKLE]
SKELETON = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23),
            (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)]


def _clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


class PoseScorer:
    """Turns a landmark sequence into fall score and inactivity.

    landmarks: list of 33 (x, y, visibility) in normalised image
    coordinates (y grows downwards), or None if no person is visible.
    """

    def __init__(self, inactivity_s=120.0, motion_threshold=0.004,
                 peak_hold_s=2.0):
        self.inactivity_s = inactivity_s
        self.motion_threshold = motion_threshold
        self.peak_hold_s = peak_hold_s
        self._hip_hist = deque(maxlen=120)     # (t, hip_y)
        self._fall_hist = deque(maxlen=120)    # (t, instant fall score)
        self._prev = None                      # previous landmarks
        self._prev_t = None
        self._still_since = None
        self._motion_ema = 0.0

    def reset_inactivity(self):
        self._still_since = None

    @staticmethod
    def torso_angle(lm):
        """Angle of the shoulder->hip line from vertical, in degrees."""
        sx = (lm[L_SHOULDER][0] + lm[R_SHOULDER][0]) / 2
        sy = (lm[L_SHOULDER][1] + lm[R_SHOULDER][1]) / 2
        hx = (lm[L_HIP][0] + lm[R_HIP][0]) / 2
        hy = (lm[L_HIP][1] + lm[R_HIP][1]) / 2
        return math.degrees(math.atan2(abs(sx - hx), abs(sy - hy) + 1e-6))

    @staticmethod
    def hip_y(lm):
        return (lm[L_HIP][1] + lm[R_HIP][1]) / 2

    @staticmethod
    def visible(lm, min_vis=0.5):
        if lm is None:
            return False
        key = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
        return sum(lm[i][2] >= min_vis for i in key) >= 3

    def update(self, landmarks, t=None):
        t = time.time() if t is None else t
        if not self.visible(landmarks):
            # pause pose alerts while nobody is visible (Section 17)
            self._prev = None
            self._still_since = None
            return {"person_visible": False, "posture": "unknown",
                    "fall_score": 0.0, "motion_energy": 0.0,
                    "inactive": False, "inactive_seconds": 0.0,
                    "torso_angle": None}

        angle = self.torso_angle(landmarks)
        hip = self.hip_y(landmarks)
        self._hip_hist.append((t, hip))

        # motion energy: mean landmark displacement per second
        energy = 0.0
        if self._prev is not None and t > self._prev_t:
            dt = t - self._prev_t
            disp = [math.dist(landmarks[i][:2], self._prev[i][:2])
                    for i in MOTION_POINTS]
            energy = sum(disp) / len(disp) / dt
        self._prev, self._prev_t = landmarks, t
        self._motion_ema = 0.7 * self._motion_ema + 0.3 * energy

        # fall: body becomes horizontal AND the hips drop quickly
        horizontal = _clip((angle - 30.0) / 40.0)          # 30..70 deg
        old = [y for tt, y in self._hip_hist if 0.6 <= t - tt <= 1.2]
        descent = _clip((hip - old[0]) / 0.25) if old else 0.0
        instant = 0.5 * horizontal + 0.5 * descent
        if descent > 0.5 and horizontal > 0.5:
            instant = max(instant, 0.9)
        self._fall_hist.append((t, instant))
        fall_score = max(s for tt, s in self._fall_hist
                         if t - tt <= self.peak_hold_s)

        # inactivity
        if self._motion_ema < self.motion_threshold:
            if self._still_since is None:
                self._still_since = t
        else:
            self._still_since = None
        still = 0.0 if self._still_since is None else t - self._still_since

        posture = "lying" if angle > 60 else (
            "leaning" if angle > 30 else "upright")
        return {
            "person_visible": True,
            "posture": posture,
            "fall_score": round(fall_score, 2),
            "motion_energy": round(self._motion_ema, 4),
            "inactive": still >= self.inactivity_s,
            "inactive_seconds": round(still, 1),
            "torso_angle": round(angle, 1),
        }


def single_frame_score(landmarks):
    """Fall score from one image only (POST /infer/pose): posture only."""
    if not PoseScorer.visible(landmarks):
        return {"person_visible": False, "posture": "unknown",
                "fall_score": 0.0}
    angle = PoseScorer.torso_angle(landmarks)
    posture = "lying" if angle > 60 else (
        "leaning" if angle > 30 else "upright")
    return {"person_visible": True, "posture": posture,
            "fall_score": round(0.5 * _clip((angle - 30.0) / 40.0), 2),
            "torso_angle": round(angle, 1)}


def ensure_model(path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        print("Downloading pose model to", path, "...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class PoseEstimator:
    """MediaPipe Pose Landmarker wrapper (one person)."""

    def __init__(self, model_path, video=True):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        self._mp = mp
        ensure_model(model_path)
        mode = (vision.RunningMode.VIDEO if video
                else vision.RunningMode.IMAGE)
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=mode, num_poses=1)
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._video = video
        self._last_ts = -1

    def detect(self, frame_bgr, timestamp_ms=None):
        """Return 33 (x, y, visibility) tuples, or None."""
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=rgb)
        if self._video:
            ts = int(time.time() * 1000) if timestamp_ms is None \
                else int(timestamp_ms)
            ts = max(ts, self._last_ts + 1)       # must increase
            self._last_ts = ts
            result = self._landmarker.detect_for_video(image, ts)
        else:
            result = self._landmarker.detect(image)
        if not result.pose_landmarks:
            return None
        return [(p.x, p.y, p.visibility if p.visibility is not None else 1.0)
                for p in result.pose_landmarks[0]]

    def close(self):
        self._landmarker.close()


def draw(frame, landmarks, text_lines=()):
    import cv2
    h, w = frame.shape[:2]
    if landmarks:
        pts = [(int(x * w), int(y * h)) for x, y, _ in landmarks]
        for a, b in SKELETON:
            cv2.line(frame, pts[a], pts[b], (0, 200, 0), 2)
        for i in MOTION_POINTS:
            cv2.circle(frame, pts[i], 4, (0, 0, 255), -1)
    for k, line in enumerate(text_lines):
        cv2.putText(frame, line, (10, 25 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)
    return frame


if __name__ == "__main__":
    import cv2
    from common.config import load_config, resolve
    cfg = load_config()
    est = PoseEstimator(resolve(cfg["pose"]["model_path"]))
    scorer = PoseScorer(cfg["thresholds"]["inactivity_s"],
                        cfg["pose"]["motion_threshold"])
    cap = cv2.VideoCapture(cfg["pose"]["camera_index"])
    if not cap.isOpened():
        raise SystemExit("Camera not available.")
    frames, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed.")
            break
        lm = est.detect(frame)
        res = scorer.update(lm)
        frames += 1
        fps = frames / (time.time() - t0)
        draw(frame, lm, [f"posture: {res['posture']}",
                         f"fall score: {res['fall_score']:.2f}",
                         f"still: {res['inactive_seconds']:.0f} s",
                         f"fps: {fps:.1f}"])
        cv2.imshow("CareGuardian pose test (q = quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    est.close()
