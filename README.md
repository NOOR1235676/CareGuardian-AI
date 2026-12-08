# CareGuardian AI

A multimodal AI-enabled patient safety and assistance prototype (AIPDD semester project, BS Artificial Intelligence, Air University, Islamabad).

CareGuardian AI combines Urdu/English speech requests (Whisper), ultrasonic hand gestures (HC-SR04 on an Arduino UNO) and camera-based fall/inactivity monitoring (MediaPipe Pose). A fusion engine cross-checks every AI output against live sensor evidence before raising an alert, then drives alert LEDs, audio acknowledgements, a Streamlit dashboard, an SQLite log and a FastAPI service.

> Educational prototype only. It is not a certified medical device or a replacement for a hospital nurse-call system.

## Team

| Member | Registration No. | Main responsibilities |
|---|---|---|
| Noor ul Eman | 231197 | Arduino firmware, serial bridge, fusion engine, actuation, FastAPI, PyInstaller, GitHub |
| Noor ul Iman | 231225 | Whisper voice pipeline, intent matching, gesture data and Random Forest classifier |
| Muqaddas Bibi | 231165 | Pose fall/inactivity monitoring, SQLite storage and analytics, Streamlit dashboard |

## AI models and tools

| Part | Model / tool | Role |
|---|---|---|
| Voice | Whisper (faster-whisper, base/small) | Pretrained multilingual speech recognition (Urdu, English) |
| Voice | Keyword + RapidFuzz intent matcher | Transcript to water / food / nurse / urgent (English, Urdu, Roman Urdu, Devanagari) |
| Gestures | Random Forest (scikit-learn), trained by the team | Distance window to single push / double push / hold / triple wave / none |
| Falls | MediaPipe Pose Landmarker (BlazePose) + OpenCV | Pretrained pose estimation, 33 landmarks per frame |
| Falls | Rule-based temporal scorer | Torso angle, hip descent and motion energy to fall score and inactivity |
| Decision | Rule-based fusion engine | R = 0.6 x P_fall + 0.4 x S_motion and rules R1 to R6 |
| Output | pyttsx3, SQLite, Streamlit + Plotly, FastAPI, PyInstaller | Audio, storage, dashboard, REST API, executable |

All inference runs locally on the laptop CPU.

## Repository structure

```
careguardian_core.py   Core monitor (runs the whole system)
config.json            Settings (port, bed zone, thresholds) - only changed values
common/                Config loader (defaults in common/config.py)
firmware/              Arduino UNO sketch
sensing/               Serial bridge, sensor evidence (presence, |dd|, faults), simulator
ai/                    Intent matcher, Whisper, gesture model, pose scorer, recording/training/evaluation scripts
fusion/                Fusion engine (rules R1-R6)
actuation/             LED/buzzer controller, audio acknowledgement
storage/               SQLite storage and analytics
api/                   FastAPI service and client
ui/                    Streamlit dashboard
deployment/            PyInstaller build script
tests/                 Automated tests and hardware check scripts
data/                  Database, recordings and results (raw audio/video not committed)
models/                Trained gesture model, downloaded pose model
```

## Setup (Windows, Python 3.13)

```powershell
git clone https://github.com/NOOR1235676/CareGuardian-AI.git
cd CareGuardian-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Whisper and the MediaPipe pose model download automatically the first time they are used (internet needed once).

### Arduino

1. Open `firmware/careguardian_firmware/careguardian_firmware.ino` in Arduino IDE 2.
2. Select **Arduino Uno** and the board's COM port, then upload.
3. Set the port in `config.json` and close the Serial Monitor before running Python.

Wiring: HC-SR04 VCC to 5V, GND to GND, Trig to D9, Echo to D10; LEDs on D2 to D5 through 220 ohm resistors; optional buzzer on D8.

## Running the system

```powershell
python careguardian_core.py --simulate          # no hardware: simulated Arduino
python careguardian_core.py                     # Arduino + gestures
python careguardian_core.py --voice --pose      # full system
streamlit run ui/dashboard.py                   # dashboard (second terminal)
uvicorn api.main:app --port 8000                # REST API, docs at /docs
python -m api.client                            # API client demo
```

## Gesture model

```powershell
python -m ai.record_gestures --member eman --session S1 --samples 40
python -m ai.train_gesture                      # report + confusion matrix in data/results/
python -m ai.train_gesture --synthetic          # simulated data, pipeline test ONLY
```

Record at least two sessions so that one session is held out for testing. Never report results from `--synthetic`.

## Tests

```powershell
python -m pytest -q                             # automated tests, no hardware
python -m tests.hw_sensor_led_check             # after wiring: sensor + LEDs (TC-01, TC-02)
python -m tests.hw_reconnect_check              # unplug/replug test (TC-07)
python -m ai.eval_voice                         # voice test set (TC-04)
python -m ai.pose                               # live pose / fall score test
```

## Executable

```powershell
.\deployment\build_exe.ps1                      # dist\CareGuardianCore.exe, dist\CareGuardianClient.exe
```

## Arduino-Python serial protocol (115200 baud)

| Direction | Message | Meaning |
|---|---|---|
| Arduino -> PC | `D,<distance_cm>,<millis>` | Distance reading (10 Hz) |
| Arduino -> PC | `E,NO_ECHO` | Invalid / timed-out reading |
| Arduino -> PC | `READY` | Firmware started |
| Arduino -> PC | `K,<command>` | Command acknowledged |
| Arduino -> PC | `E,BAD_CMD` | Unknown or malformed command |
| PC -> Arduino | `L,<1-4>,<0-3>` | LED n: off / on / slow blink / fast blink |
| PC -> Arduino | `B,<0\|1>` | Buzzer off / on |
| PC -> Arduino | `A,0` | All actuators off |
| PC <-> Arduino | `P` -> `OK` | Heartbeat (every 2 s) |

LEDs: 1 = Water, 2 = Food, 3 = Nurse, 4 = Urgent / fall / inactivity (fast blink = confirmed fall, slow blink = suspected fall or inactivity).

## Changes from the proposal (to be noted in the report)

- Protocol: added LED mode 3 (fast blink) and `K,<command>` acknowledgements (used for the TC-02 latency test).
- Gesture window: 2.0 s instead of 1.5 s, so a complete double push fits in one window; a gesture is only classified once it is finished.
- MediaPipe: the Tasks API (PoseLandmarker) is used because newer MediaPipe versions removed the old `mp.solutions.pose` API.
- Voice: faster-whisper (an optimised Whisper implementation) for lower CPU latency.

## Progress

- [x] Firmware, serial bridge, auto-reconnect (2.9 s measured)
- [x] Fusion engine, actuation, audio, storage, API, dashboard, simulator, tests
- [ ] Sensor and LED wiring and hardware checks
- [ ] Gesture data collection (2 sessions) and model training
- [ ] Voice test set and evaluation; pose tests with staged falls
- [ ] Threshold calibration, full test plan, executable on a second machine
- [ ] Report, slides and demonstration video
