# CareGuardian AI

A multimodal AI-enabled patient safety and assistance prototype (AIPDD semester project, BS Artificial Intelligence, Air University, Islamabad).

CareGuardian AI combines Urdu/English speech requests (Whisper), ultrasonic hand gestures (HC-SR04 on an Arduino UNO) and camera-based fall/inactivity monitoring (MediaPipe Pose). A fusion engine cross-checks every AI output against live sensor evidence before raising an alert, then drives alert LEDs, a Streamlit dashboard, an SQLite log and a FastAPI service.

> Educational prototype only. It is not a certified medical device or a replacement for a hospital nurse-call system.

## Team

| Member | Registration No. | Main responsibilities |
|---|---|---|
| Noor ul Eman | 231197 | Arduino firmware, serial bridge, fusion engine, actuation, FastAPI, PyInstaller, GitHub |
| Noor ul Iman | 231225 | Whisper voice pipeline, intent matching, gesture data and Random Forest classifier |
| Muqaddas Bibi | 231165 | Pose fall/inactivity monitoring, SQLite storage and analytics, Streamlit dashboard |

## Repository structure

```
firmware/     Arduino UNO sketch (sensor sampling, LED/buzzer control, serial protocol)
sensing/      Python serial bridge to the Arduino
ai/           Whisper intent, gesture classifier, pose fall/inactivity scoring
fusion/       Rule-based fusion engine (AI output + sensor evidence -> decision)
actuation/    LED / buzzer / audio acknowledgement control
storage/      SQLite logging and CSV export
api/          FastAPI inference service and client
ui/           Streamlit dashboard
deployment/   PyInstaller build files
tests/        Automated tests and hardware check scripts
data/         Local datasets (raw audio/video is not committed)
```

## Setup (Windows)

```powershell
git clone <repository-url>
cd CareGuardian
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Python 3.13 is used by the whole team.

### Arduino

1. Open `firmware/careguardian_firmware/careguardian_firmware.ino` in Arduino IDE 2.
2. Select **Arduino Uno** and the board's COM port, then upload.
3. Close the Serial Monitor before running any Python script (the port can only be opened by one program).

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

LEDs: 1 = Water, 2 = Food, 3 = Nurse, 4 = Urgent.

## Hardware checks

Run from the project root with the Arduino connected:

```powershell
python -m sensing.serial_bridge          # commands, acknowledgements, reading rate
python -m tests.hw_reconnect_check       # unplug/replug test (target: back online <= 5 s)
```

## Progress

- [x] Firmware: 10 Hz sampling, LED modes, buzzer, heartbeat, command acknowledgements
- [x] Serial bridge: stale-data handling, heartbeat, offline detection, auto-reconnect (measured 2.9 s after plug-in)
- [ ] Sensor and LED wiring
- [ ] Gesture data collection and classifier
- [ ] Voice pipeline
- [ ] Pose fall/inactivity monitoring
- [ ] Fusion engine and actuation
- [ ] Storage, dashboard and API
- [ ] PyInstaller executable and full test plan
